# SPDX-License-Identifier: MIT
"""Unrestricted temperature-1 sampling with a deterministic draft.

Draw once from the target for each visited prefix. An equal proposal lets
us use the next row already evaluated on exactly that prefix. At the first
difference, commit the sampled token, discard the unvisited rows and let
the normal vLLM commit code restore the caches. No sampling from the draft
distribution and no rejection of a target draw. This path is opt-in.
"""
from functools import wraps
import math
import os

def applicable(params):
    # vLLM represents disabled top-k by either 0 or -1. Explicit
    # compatibility list only. Leave other processors with the runner.
    if params is None or getattr(params, "temperature", None) != 1.0:
        return False
    if getattr(params,"top_k",None) not in (0,-1) or getattr(params,"top_p",None)!=1.0:
        return False
    if any(getattr(params,n,0) for n in ("frequency_penalty","presence_penalty","min_p","min_tokens")):
        return False
    if getattr(params,"repetition_penalty",1.0)!=1.0 or getattr(params,"n",1)!=1:
        return False
    if any(getattr(params,n,None) is not None for n in ("logprobs","prompt_logprobs","structured_outputs","guided_decoding")):
        return False
    return not any(getattr(params,n,None) for n in ("logit_bias","allowed_token_ids","bad_words","_bad_words_token_ids",
                                                    "logits_processors","extra_args","thinking_token_budget"))

def labels(spec, lengths, read):
    """Fetch exact verified final taps for each requested logical row."""
    import torch
    engine = spec.engine
    if not engine.pending or not lengths:
        raise RuntimeError("Missing target verification")
    slots={i:spec.submitted[i] for i in lengths}
    if len(set(slots.values()))!=len(lengths):
        raise RuntimeError("Repeated physical slot")
    solo=getattr(engine,"solo",None)
    packed=None
    result={}
    for i,slot in slots.items():
        n=lengths[i]
        if n<1 or not 0<=slot<engine.batch or n!=engine.live[slot]:
            raise RuntimeError("Inconsistent target verification shape")
        if engine.tail is not None:
            rows=read(engine.tail[slot][-1]).reshape(-1,2304)
        elif slot==0 and solo is not None and solo.pending:
            if n>solo.pending:
                raise RuntimeError("Missing solo candidate prefix")
            rows=read(solo.taps[-1]).reshape(-1,2304)
        else:
            if slot>=getattr(engine,"verified_slots",engine.batch):
                raise RuntimeError("Unverified slot in a compacted batch")
            if packed is None:
                packed=read(engine.taps[-1]).reshape(engine.batch,engine.width,2304)
            rows=packed[slot]
        if n>len(rows):
            raise RuntimeError("Missing target tap rows")
        result[i]=rows[:n]
    return torch.cat(list(result.values()),dim=0).contiguous()

def logits(adapter,lengths):
    """Read all target scores in canonical, unpadded vocabulary order."""
    import torch
    import ttnn
    model=adapter.model[0]
    hidden=labels(adapter._spec,lengths,ttnn.to_torch)
    scores=[]
    for group in hidden.split(16):
        n=len(group)
        shape=(1,1,n,2304)
        h=ttnn.from_torch(group.contiguous().reshape(shape),dtype=ttnn.float32,
                          layout=ttnn.TILE_LAYOUT,device=model.mesh_device)
        out=model._head(h,row_major=True)
        s=ttnn.to_torch(out).float().reshape(n,-1)
        if s.shape[1]<model.V:
            raise RuntimeError("Short target vocabulary")
        scores.append(s[:,:model.V])
        del out,h
    return scores[0] if len(scores)==1 else torch.cat(scores,dim=0)

def sample(row,u):
    """Inverse transform with a 2-stage CDF. Input is a soft-capped logit vector."""
    import numpy as np
    if not 0.<=u<1. or row.ndim!=1 or not len(row):
        raise ValueError("Invalid target draw")
    # Use float64 for masses and the CDF. Subtract the max so this also
    # handles models with a larger softcap.
    z=np.exp(np.subtract(row,row.max(),dtype=np.float64))
    block=256
    n=(len(z)//block)*block
    parts=np.empty(n//block+int(n<len(z)),dtype=np.float64)
    if n:np.sum(z[:n].reshape(-1,block),axis=1,out=parts[:n//block])
    if n<len(z):parts[-1]=z[n:].sum()
    np.cumsum(parts,out=parts)
    if not math.isfinite(float(parts[-1])) or parts[-1]<=0.:
        raise ValueError("Nonfinite target distribution")
    point=min(float(u*parts[-1]),math.nextafter(float(parts[-1]),0.))
    index=int(parts.searchsorted(point,side="right"))
    lo=index*block
    residual=point-(float(parts[index-1]) if index else 0.)
    cdf=np.cumsum(z[lo:lo+block])
    hit=int(cdf.searchsorted(min(residual,math.nextafter(float(cdf[-1]),0.)),side="right"))
    return lo+hit

def use(runner,key):
    adapter=getattr(runner,'model',None)
    spec=getattr(adapter,'_spec',None)
    if not hasattr(spec,'submitted') or getattr(spec.engine,'repeat',None) is not None:
        return False
    state=getattr(runner,'requests',{}).get(key)
    if not applicable(getattr(state,'sampling_params',None)):
        return False
    # Disabled by default. A diagnostic switch uses the same sampling code
    # but suppresses proposals entirely, as an independent control.
    return True

def choose(step, ids, picked, scores, draw, check=False, lut=None, pairs=None):
    """Sample in request order. Unused rows must never advance a request's RNG."""
    output=ids.clone()
    k=0
    for i,n in picked.items():
        if n>ids.shape[1] or n!=1+int(step.num_valid_drafts[i]):
            raise RuntimeError("Invalid sampled block")
        if check:
            import numpy as np
            candidates = (scores[k:k+n].argmax(axis=-1) if lut is None else
                          np.array([lut.score[w[:lut.width]].argmax() for w in scores[k:k+n]]))
            if not np.array_equal(candidates,ids[i,:n].cpu().numpy()):
                raise RuntimeError("Rescored candidate differs from the original target head")
        for j in range(n):
            if pairs and i in pairs and j+1<n:
                offer = int(step.draft_token_ids[i,j])
                token=lut.coupled(scores[k+j],draw(i),pairs[i][j],offer)
            else:
                token=(sample if lut is None else lut.draw)(scores[k+j],draw(i))
            output[i,j]=token
            if j+1==n or token!=int(step.draft_token_ids[i,j]):
                break
        k+=n
    if len(scores)!=k:
        raise RuntimeError("Extra target rows")
    return output

def install(cls,mode):
    if mode not in ('anchor','propose','check'):
        raise ValueError('INKLING_SAMPLE_TARGET needs anchor, propose or check')
    pair_mode=os.getenv("INKLING_SAMPLE_PAIR", "")
    if pair_mode:
        if mode=="anchor" or pair_mode not in ("survey","enable") or not os.getenv("INKLING_SAMPLE_RAW"):
            raise ValueError("Invalid sampled proposal mode")
        from . import pair_draft
        pair_draft.publish_class(cls,use,pair_mode)
    ordinary=cls._request_is_speculable
    walk=cls.walk_spec_acceptance
    if getattr(walk,'_inkling_random',False):return

    @wraps(ordinary)
    def allowed(self,key):
        return ordinary(self,key) or (mode!='anchor' and use(self,key))
    @wraps(walk)
    def verify(self,model_input,argmax_ids):
        import torch
        keys=model_input.row_req_ids
        picked={i:1+int(model_input.num_valid_drafts[i]) for i,r in enumerate(keys) if use(self,r)}
        if not picked:
            return walk(self,model_input,argmax_ids)
        if mode=='anchor' and any(n!=1 for n in picked.values()):
            raise RuntimeError('Unexpected proposal in the anchor-only sample control')
        def draw(i):
            state=self.requests[keys[i]]
            rng=state.generator
            if state.sampling_params.seed is not None and rng is None:
                raise RuntimeError("Missing request generator")
            return torch.rand((),dtype=torch.float64,device="cpu",generator=rng).item()
        raw=os.getenv("INKLING_SAMPLE_RAW", "")
        if raw:
            from .target_words import verified
            scores,lut=verified(self.model,picked,logits,raw=='audit')
        else:
            scores,lut=logits(self.model,picked).numpy(),None
        pairs=pair_draft.submitted(self,model_input,picked) if pair_mode else {}
        if pairs:
            count,second=getattr(self,'_inkling_pair_usage',(0,0))
            before=count
            for i,seq in pairs.items():
                count+=len(seq)
                second+=sum(int(model_input.draft_token_ids[i,j])==v[1] for j,v in enumerate(seq))
            if not before or before//512!=count//512:
                print(f"[proposal law] {pair_mode} steps={count} alternatives={second}",flush=True)
            self._inkling_pair_usage=(count,second)
        selected=choose(model_input,argmax_ids,picked,scores,draw,mode=='check',lut,
                        pairs if pair_mode=='enable' else None)
        if mode=='anchor':
            # Allow the inner acceptance code to see these specific IDs as
            # resolved, without admitting drafts for them at the next step.
            self._inkling_anchor_ids={keys[i] for i in picked}
        # On mixed batches the plugin computes host tokens for all rows, even
        # those we have already resolved. Isolate only the seeded streams it
        # must leave untouched. Unseeded requests use the runner's shared RNG.
        saved = []
        if len(picked)!=len(keys) and any(i not in picked and not ordinary(self,key)
                                         for i,key in enumerate(keys)):
            for i in picked:
                rng=self.requests[keys[i]].generator
                if rng is not None:
                    saved.append((rng,rng.get_state()))
        try:
            committed,counts=walk(self,model_input,selected)
        finally:
            if mode=='anchor':self._inkling_anchor_ids=set()
            for rng, state in saved:
                rng.set_state(state)
        if saved and not getattr(self,'_inkling_isolated_seeds',False):
            print("[sample target] isolated seeded streams in mixed sampling",flush=True)
            self._inkling_isolated_seeds=True
        total,proposed,retained=getattr(self,'_inkling_random_stats',(0,0,0))
        tick=total==0 or total//128!=(total+len(picked))//128
        total+=len(picked)
        proposed+=sum(n-1 for n in picked.values())
        retained+=sum(int(counts[i])-1 for i in picked)
        self._inkling_random_stats=total,proposed,retained
        if tick:print(f"[sample target] {mode} rows={total} proposed={proposed} accepted={retained}",flush=True)
        if tick and raw=='audit':
            print(f"[target scores] identical={self.model._spec.engine.checked_logits}",flush=True)
        return committed,counts
    verify._inkling_random=True
    if mode=='anchor':
        @wraps(ordinary)
        def control(self,key):
            return key in getattr(self,'_inkling_anchor_ids',()) or ordinary(self,key)
        cls._request_is_speculable=control
    else:cls._request_is_speculable=allowed
    cls.walk_spec_acceptance=verify
