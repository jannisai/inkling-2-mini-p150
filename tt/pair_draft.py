# SPDX-License-Identifier: MIT
"""Draft one of two alternatives then couple the verified token to the draft.

This serves the single-request lane only. Maintain a distinct record for
each live request because the verified step can also contain arrivals.
Each pair's distribution is fixed by the current logits of the drafter
before any of its random choices are made. Later pairs may rely on the
greedy continuation of the draft model. This changes their utility as
proposals, but not the validity of the target distribution.
"""
from functools import wraps
import math

def distribution(offers, limit, width, scale=1.):
    """The proposal law is intentionally restricted to the two leading IDs."""
    if not 0. < scale <= 8.:
        raise ValueError("Invalid pair temperature")
    result=[]
    for a,b,hi,lo in offers[:limit]:
        if not (0 <= a < width and 0 <= b < width and a != b):
            raise RuntimeError("The draft must name two distinct vocabulary entries")
        if not (math.isfinite(hi) and math.isfinite(lo) and hi >= lo):
            raise RuntimeError("Invalid draft order")
        t = math.exp((lo-hi)/scale)
        # Very certain proposals can be treated as deterministic outright.
        first = 1. if t < 1.e-7 else 1./(1.+t)
        result.append((a,b,first))
    return result

def state_of(runner,key):
    """Lazily create a separate proposal RNG. No sharing across requests."""
    import numpy as np
    live = runner.requests
    records = getattr(runner, '_inkling_pair_records', {})
    for old in list(records):
        if records[old][0] is not live.get(old):
            del records[old]
    if key not in records:
        seed = live[key].sampling_params.seed
        init = None if seed is None else [int(seed) % (1 << 64), 0x7EA4]
        records[key] = [live[key], np.random.default_rng(init), None]
    runner._inkling_pair_records = records
    return records[key]

def publish_class(cls, use, method):
    publish = cls._publish_draft
    if getattr(publish,'_paired',False):
        return
    @wraps(publish)
    def accept(self,req_id,tokens):
        record = getattr(self,'_inkling_pair_records',{}).get(req_id)
        if record:
            record[2] = None
        if not tokens or not use(self,req_id):
            return publish(self,req_id,tokens)
        e = self.model._spec.engine
        table = getattr(e,'paired_offer',None)
        if not table:
            return publish(self,req_id,tokens)
        if tuple(tokens) != tuple(v[0] for v in table[:len(tokens)]):
            raise RuntimeError("Unexpected scheduler candidate order")
        # No other row can use this solo sample.
        e.paired_offer = None
        record=state_of(self,req_id)
        pairs=distribution(table,len(tokens),e.model.V)
        if method=='survey':
            offered=list(tokens)
        else:
            offered=[a if record[1].random()<p else b for a,b,p in pairs]
        record[2]=(tuple(offered),pairs)
        return publish(self,req_id,offered)
    accept._paired=True
    cls._publish_draft=accept

def submitted(runner, step, picked):
    result={}
    records=getattr(runner,'_inkling_pair_records',{})
    for i,n in picked.items():
        name=step.row_req_ids[i]
        rec=records.get(name)
        if rec is None or rec[0] is not runner.requests[name] or rec[2] is None:
            continue
        tokens,pairs=rec[2]
        rec[2]=None
        if n>1:
            if tuple(step.draft_token_ids[i,:n-1].tolist())!=tokens[:n-1]:
                raise RuntimeError("Submitted proposal record does not match verification")
            result[i]=pairs[:n-1]
    return result
