"""Greedy DSpark proposals with an optional load-time calibration of the draft head."""
import json
import os
from pathlib import Path

import torch
import ttnn
from safetensors.torch import load_file
from safetensors import safe_open


class Draft:
    """One sequence, BF16 draft, shared target token embedding and vocabulary projection.

    append consumes only target-confirmed features. propose reads that history without
    modifying it, so a rejected draft cannot enter the next block's context.
    """
    def __init__(self, target, root):
        root = Path(root)
        config = json.loads((root / "config.json").read_text())
        self.cfg = config["mtp_config"]
        self.cap = config["text_config"]["final_logit_softcapping"]
        if (self.cfg["hidden_size"], self.cfg["block_size"], self.cfg["target_layer_ids"]) != (2304, 8, [5,23,41,48]):
            raise ValueError("Unsupported MTP architecture")
        self.target = target
        self.device = target.mesh_device
        self.ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
                        math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
        self.sdpa = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=self.device.compute_with_storage_grid_size(),
                                          q_chunk_size=32, k_chunk_size=32, exp_approx_mode=False)
        raw = load_file(str(root / "mtp.safetensors"))
        self.alpha = raw["fuse_weight"].float().softmax(-1).tolist()
        self.norm_gains = {}
        self.layers = []
        for i in range(3):
            prefix = f"layers.{i}."
            def mat(*names):
                return self._matrix(torch.cat([raw[prefix+n+".weight"] for n in names],dim=0))
            layer = dict(qkv=mat("self_attn.q_proj","self_attn.k_proj","self_attn.v_proj"),
                         out=mat("self_attn.o_proj"), gu=mat("mlp.gate_proj","mlp.up_proj"), down=mat("mlp.down_proj"),
                         kv_ctx=mat("self_attn.k_proj_ctx","self_attn.v_proj_ctx"))
            for name in ("input_layernorm","post_attention_layernorm","self_attn.q_norm","self_attn.k_norm",
                         "self_attn.k_norm_ctx","dflare_norm"):
                layer[name] = self._row(raw[prefix+name+".weight"])
            self.layers.append(layer)
        self.final = self._row(raw["norm.weight"])
        self.mask_rows = self._upload(raw["mask_embed"].expand(31,-1)[None,None])
        p = "markov_head."
        self.anchor_norm = self._row(raw[p+"dflare_norm.weight"])
        self.rank = rank = self.cfg["markov_rank"]
        rw = raw[p+"rnn_proj.weight"]
        self.context_w = self._matrix(rw[:,2*rank:])
        self.next_w = self._matrix(rw[:,:2*rank])
        self.rnn_bias = self._row(raw[p+"rnn_proj.bias"],ttnn.float32)
        self.state0 = self._row(torch.zeros(rank))
        self.words = ttnn.from_torch(raw[p+"markov_w1.weight"].contiguous(), device=self.device,
                                     dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        projection,bias = raw[p+"hidden_out.weight"].float(),raw[p+"hidden_out.bias"].float()
        index = json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
        key = "model.llm.unembed.weight"
        with safe_open(str(root/index[key]),framework="pt") as weights:
            head = weights.get_slice(key)
            vocab = min(target.V, getattr(self, "draft_vocab", 0) or target.V)
            tail = getattr(self, "tail_size", 0)
            if tail and (not self.ranking or not 0 < abs(tail) < vocab < target.V or tail % 32):
                raise ValueError("Prompt columns require a ranked shortlist and a smaller multiple of 32")
            self.proposal_head = target.lm_head
            self.token_map = None
            if vocab < target.V and getattr(self, "ranking", None):
                from .draft_rank import shortlist
                ids = torch.tensor(shortlist(self.ranking, root, target.V, vocab))
                if tail:
                    # Negative size is the control with identical column grouping.
                    fixed = shortlist(self.ranking, root, target.V, vocab-abs(tail))
                    fallback = sorted(set(ids.tolist()).difference(fixed))
                    ids = torch.tensor(fixed + fallback)
                    if tail > 0:
                        from .kernels.draft_tail import PromptTail
                        self.prompt_tail = PromptTail(fixed, fallback, head[:target.V], projection, bias)
                head = head[:target.V].index_select(0, ids)
                self.token_map = ttnn.from_torch(ids.int().reshape(-1, 16), device=self.device,
                                                   dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            calibration = os.getenv("INKLING_DRAFT_CALIBRATION")
            if calibration:
                if self.token_map is None or tail:
                    raise ValueError("DSpark calibration requires a fixed ranked shortlist")
                from .draft_calibration import calibrated_heads
                proposal, head, extra = calibrated_heads(calibration, self.ranking, head, ids)
                print("[inkling] loaded rank-32 DSpark correction for 32768 draft tokens", flush=True)
                self.proposal_head = self._upload(proposal.T[None, None], ttnn.bfloat8_b)
                del proposal
            elif vocab < target.V:
                # Shortlists restrict only the speculation. Verification always
                # considers the entire target vocabulary, including special IDs.
                self.proposal_head = self._upload(head[:vocab].T[None, None], ttnn.bfloat8_b)
            folded = torch.empty(vocab,rank,dtype=torch.bfloat16)
            offset = torch.empty(vocab,dtype=torch.bfloat16)
            for i in range(0,vocab,2048):
                w=head[i:min(i+2048,vocab)].float()
                folded[i:i+len(w)] = (w@projection).bfloat16()
                intercept = w@bias
                if calibration:
                    intercept += extra[i:i+len(w)]
                offset[i:i+len(w)] = intercept.bfloat16()
        self.corr_w = self._matrix(folded)
        self.corr_bias = self._row(offset,ttnn.float32)
        self.reset()

    def reset(self):
        self.length = 0
        self.kv = [None]*3
        self.last = None

    def _upload(self, x, dtype=ttnn.bfloat16):
        return ttnn.from_torch(x.contiguous(),device=self.device,dtype=dtype,layout=ttnn.TILE_LAYOUT)

    def _row(self, v, dtype=ttnn.bfloat16):
        w = self._upload(v.reshape(1,1,1,-1),dtype)
        if v.numel() == 2304 and dtype == ttnn.bfloat16:
            self.norm_gains[id(w)] = v.detach().bfloat16().clone()
        return w

    def _matrix(self, w):
        return self._upload(w.T[None,None])

    def _linear(self, x, w, dtype=ttnn.bfloat16):
        return ttnn.matmul(x,w,compute_kernel_config=self.ck,dtype=dtype)

    def _proposal_logits(self, h):
        # A full-vocabulary draft can share the packed target head too.
        if self.proposal_head is None:
            return self.target._unembed(h, self.ck)
        return self._linear(h, self.proposal_head)

    def _norm(self, x, w):
        return ttnn.rms_norm(x,weight=w,epsilon=self.cfg["rms_norm_eps"],compute_kernel_config=self.ck)

    def _angles(self, start, count):
        freq=self.cfg["rope_theta"]**(-torch.arange(0,128,2,dtype=torch.float32)/128)
        theta=torch.arange(start,start+count)[:,None]*freq
        return tuple(self._upload(a.repeat(1,2)[None,None],ttnn.float32) for a in (theta.cos(),theta.sin()))

    @staticmethod
    def _rotate(x, angles):
        xf=ttnn.typecast(x,ttnn.float32)
        half=ttnn.concat([ttnn.neg(xf[:,:,:,64:]),xf[:,:,:,:64]],dim=-1)
        return ttnn.typecast(ttnn.add(ttnn.mul(xf,angles[0]),ttnn.mul(half,angles[1])),ttnn.bfloat16)

    @staticmethod
    def _heads(x, count):
        return ttnn.permute(ttnn.reshape(x,(1,x.shape[-2],count,128)),(0,2,1,3))

    def _mix(self, taps, i, w, *, mixed=None):
        if mixed is not None:
            out = mixed[i]
        else:
            out=ttnn.mul(taps[0],self.alpha[i][0])
            for x,a in zip(taps[1:],self.alpha[i][1:]):
                out=ttnn.add(out,ttnn.mul(x,a))
        return ttnn.typecast(self._norm(out,w),ttnn.bfloat16)

    def append(self, taps, keep):
        """Append the first keep rows of the four target features, in absolute sequence order."""
        if len(taps)!=4 or not 0<keep<=taps[0].shape[-2]:
            raise ValueError("A draft update needs four target features and a nonempty accepted prefix")
        taps=[ttnn.typecast(ttnn.typecast(t[:,:,:keep,:],ttnn.bfloat16),ttnn.float32) for t in taps]
        angles=self._angles(self.length,keep)
        latest=[]
        for i,(k,v) in enumerate(self._project_context(taps, angles)):
            old=self.kv[i]
            latest.append((k,v) if old is None else (ttnn.concat([old[0],k],dim=2),ttnn.concat([old[1],v],dim=2)))
        self.last=self._mix([t[:,:,keep-1:keep,:] for t in taps],3,self.anchor_norm)
        self.kv=latest
        self.length+=keep

    def _project_context(self, taps, angles, *, mixed=None):
        """Project the four confirmed target features once for each draft layer."""
        latest=[]
        for i,layer in enumerate(self.layers):
            h=self._mix(taps,i,layer["dflare_norm"],mixed=mixed)
            kv=self._linear(h,layer["kv_ctx"])
            limit = 4096 if os.getenv("INKLING_DRAFT_PROMPT_IO") in ("split", "both") else 128
            if kv.shape[2] <= limit and getattr(self, "batch", None) and os.getenv("INKLING_DRAFT_HEAD_TILES") == "1":
                from .kernels.draft_batch import split
                k,v = split(kv)
            else:
                k=self._heads(kv[:,:,:,:1024],8)
                v=self._heads(kv[:,:,:,1024:],8)
            k=self._rotate(self._norm(k,layer["self_attn.k_norm_ctx"]),angles)
            latest.append((k,v))
        return latest

    def _attention_inputs(self):
        pad=(-self.length)%32
        masks=[]
        for window in (0,self.cfg["sliding_window_size"]):
            mask=torch.zeros((1,1,32,self.length+pad+32),dtype=torch.bfloat16)
            mask[:,:,:,self.length:self.length+pad]=-float("inf")
            mask[:,:,:,self.length+pad+8:]=-float("inf")
            if window and self.length>window:
                mask[:,:,:,:self.length-window]=-float("inf")
            masks.append(self._upload(mask))
        return pad,masks,self._angles(self.length,32)

    def propose(self, anchor, count):
        if self.last is None or not 1<=count<=7:
            raise ValueError("Draft needs confirmed context and one to seven proposal slots")
        return self._run_proposal(anchor, count, *self._attention_inputs())

    def _run_proposal(self, anchor, count, pad, masks, angles):
        base_row=ttnn.typecast(self.target._embed(anchor),ttnn.bfloat16)
        x=ttnn.concat([base_row,self.mask_rows],dim=2)
        for i,layer in enumerate(self.layers):
            qkv=self._linear(self._norm(x,layer["input_layernorm"]),layer["qkv"])
            q=self._rotate(self._norm(self._heads(qkv[:,:,:,:3072],24),layer["self_attn.q_norm"]),angles)
            k=self._rotate(self._norm(self._heads(qkv[:,:,:,3072:4096],8),layer["self_attn.k_norm"]),angles)
            v=self._heads(qkv[:,:,:,4096:],8)
            ck,cv=self.kv[i]
            if pad:
                padding=[(0,0),(0,0),(0,pad),(0,0)]
                ck,cv=ttnn.pad(ck,padding,0),ttnn.pad(cv,padding,0)
            k,v=ttnn.concat([ck,k],dim=2),ttnn.concat([cv,v],dim=2)
            y=ttnn.transformer.scaled_dot_product_attention(q,k,v,attn_mask=masks[int(i in self.cfg["local_layer_ids"])],
                                    is_causal=False,program_config=self.sdpa,compute_kernel_config=self.ck)
            y=ttnn.reshape(ttnn.permute(y,(0,2,1,3)),(1,1,32,3072))
            x=ttnn.add(x,self._linear(y,layer["out"]))
            gu=self._linear(self._norm(x,layer["post_attention_layernorm"]),layer["gu"])
            act=ttnn.mul(ttnn.silu(gu[:,:,:,:9216]),gu[:,:,:,9216:])
            x=ttnn.add(x,self._linear(act,layer["down"]))
        h=self._norm(x,self.final)
        logits=self._proposal_logits(h)
        ctx=ttnn.add(self._linear(ttnn.concat([h,ttnn.repeat(self.last,(1,1,32,1))],dim=3),
                                  self.context_w,ttnn.float32),self.rnn_bias)
        prev=ttnn.typecast(anchor,ttnn.uint32)
        state=self.state0
        result=[]
        for j in range(1,count+1):
            emb=ttnn.embedding(prev,self.words)
            emb=ttnn.reshape(ttnn.to_layout(emb,ttnn.TILE_LAYOUT),(1,1,1,self.rank))
            raw=ttnn.typecast(ttnn.add(self._linear(ttnn.concat([state,emb],dim=3),self.next_w,ttnn.float32),
                                       ctx[:,:,j:j+1,:]),ttnn.bfloat16)
            gate=ttnn.sigmoid(raw[:,:,:,:self.rank])
            candidate=ttnn.tanh(raw[:,:,:,self.rank:2*self.rank])
            latent=ttnn.tanh(raw[:,:,:,2*self.rank:])
            state=ttnn.add(ttnn.mul(gate,state),ttnn.mul(ttnn.rsub(gate,1.),candidate))
            corr=ttnn.typecast(ttnn.add(self._linear(latent,self.corr_w,ttnn.float32),self.corr_bias),ttnn.bfloat16)
            prev=self._choose(ttnn.add(logits[:,:,j:j+1,:],corr))
            result.append(prev)
        return result

    def _choose(self, score):
        score=ttnn.typecast(score,ttnn.float32)
        score=ttnn.mul(ttnn.tanh(ttnn.mul(score,1/self.cap)),self.cap,dtype=ttnn.bfloat16)
        return ttnn.reshape(ttnn.argmax(ttnn.to_layout(score,ttnn.ROW_MAJOR_LAYOUT),dim=3),(1,1))
