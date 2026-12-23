# SPDX-License-Identifier: MIT
"""Unrestricted temperature 1 sampling and speculative rollback. Host tests only."""
import unittest
from types import SimpleNamespace as N
from unittest.mock import patch
import math
import numpy as np
import torch
from tt import sample_target as target

def params(**kw):
    d=dict(temperature=1.,top_k=0,top_p=1.,min_p=0.,seed=42)
    return N(**(d|kw))
def taps(k,start=0):
    return [torch.arange(start,start+k,dtype=torch.float).view(k,1).expand(k,2304)]
def engine():
    return N(batch=3,width=2,pending=True,tail=None,verified_slots=3,live=[2,2,1],taps=taps(6),solo=None,repeat=None)
def spec():
    return N(engine=engine(),submitted=[2,0,1])

class SampleTest(unittest.TestCase):
    def test_selective(self):
        for k in (-1,0):self.assertTrue(target.applicable(params(top_k=k)))
        for key,val in dict(top_k=20,temperature=.9,top_p=.99,min_p=.01,presence_penalty=-.5,min_tokens=3,
                     frequency_penalty=.01,repetition_penalty=1.1,n=3,logprobs=0,prompt_logprobs=0,
                     bad_words=['stop'],structured_outputs={},thinking_token_budget=100,extra_args={'budget':1},
                     logit_bias={1:.2},allowed_token_ids=[1],logits_processors=[1]).items():
            self.assertFalse(target.applicable(params(**{key:val})),key)
    def test_quantile(self):
        rng=np.random.default_rng(20261222)
        for size in (1,13,256,257,1536,200058):
            v=rng.normal(size=size).astype(np.float32)
            prob=np.exp(v.astype(np.float64)-float(v.max()))
            f=np.cumsum(prob/np.sum(prob))
            for u in [0.,*rng.uniform(size=12)]:
                self.assertEqual(target.sample(v,u),int(f.searchsorted(u,side='right')))
        z=np.full(262,-np.inf,np.float32);z[254:258]=0.
        for u,want in [(0.,254),(.25,255),(.5,256),(.75,257),(math.nextafter(1.,0.),257)]:
            self.assertEqual(target.sample(z,u),want)
        with self.assertRaises(ValueError):target.sample(np.array([1.,np.nan]),.75)
    def test_layout(self):
        data=spec()
        def rows():return target.labels(data,{0:1,1:data.engine.live[0],2:2},lambda t:t)[:,0].tolist()
        self.assertEqual(rows(),[4,0,1,2,3])
        data.engine.solo=N(pending=3,taps=taps(6,10));data.engine.live[0]=3
        self.assertEqual(rows(),[4,10,11,12,2,3])
        data.engine.tail=[taps(3,20),taps(2,30),taps(1,40)]
        self.assertEqual(rows(),[40,20,21,22,30,31])
        data.engine.tail=None;data.engine.verified_slots=0
        self.assertEqual(target.labels(data,{1:3},lambda t:t)[:,0].tolist(),[10,11,12])
        with self.assertRaises(RuntimeError):rows()
        data.engine.live[0]=1
        with self.assertRaises(RuntimeError):target.labels(data,{1:3},lambda t:t)
    def test_stops_at_mismatch(self):
        step=N(num_valid_drafts=[2,0,2],draft_token_ids=torch.tensor([[0,1],[0,0],[1,1]]))
        ids=torch.zeros(3,3,dtype=torch.int32)
        ids[1,0]=55
        scores=np.zeros((6,2),np.float32)
        draws=[]
        angles=iter([.1,.9,.9,.1])
        def draw(i):
            draws.append(i)
            return next(angles)
        result=target.choose(step,ids,{0:3,2:3},scores,draw,True)
        self.assertEqual(result.tolist(),[[0,1,1],[55,0,0],[0,0,0]])
        self.assertEqual(draws,[0,0,0,2])
        self.assertEqual(int(ids[0,1]),0)
        ids[0,2]=1
        with self.assertRaises(RuntimeError):target.choose(step,ids,{0:3,2:3},scores,draw,True)
    def test_probabilities_are_target(self):
        # Exhaustive two-token draws. On a mismatch the second draw
        # comes from a new verification anchored at the first sampled ID.
        uniforms=(.125,.375,.625,.875)
        for draft in (0,1):
            step=N(num_valid_drafts=[1],draft_token_ids=torch.tensor([[draft]]))
            p=np.array([[.25,.75],[.50,.50],[.75,.25]])
            ids=torch.from_numpy(p[[0,draft+1]].argmax(1)).reshape(1,-1)
            outcomes=np.zeros((2,2),int)
            for u in uniforms:
                for v in uniforms:
                    draws=iter([u,v])
                    r=target.choose(step,ids,{0:2},np.log(p[[0,draft+1]]),lambda i:next(draws),True)
                    left=int(r[0,0])
                    right=int(r[0,1]) if left==draft else target.sample(np.log(p[left+1]),next(draws))
                    outcomes[left,right]+=1
            np.testing.assert_array_equal(outcomes,[[2,2],[9,3]])
    def test_runner_opt_in(self):
        class Runner:
            def _request_is_speculable(self,k):return k=='greedy'
            def walk_spec_acceptance(self,step,values):
                return values,torch.ones(values.shape[0],dtype=torch.int)
        r=Runner()
        r.model=N(_spec=spec())
        r.requests={'one':N(sampling_params=params(),generator=torch.Generator().manual_seed(7)),
                    'greedy':N(sampling_params=params(temperature=0.)), 'top':N(sampling_params=params(top_k=8))}
        target.install(Runner,'propose')
        self.assertTrue(r._request_is_speculable('one'))
        self.assertTrue(r._request_is_speculable('greedy'))
        self.assertFalse(r._request_is_speculable('top'))
        s=N(row_req_ids=list(r.requests),num_valid_drafts=[0,0,0])
        ids=torch.tensor([[0],[1],[2]])
        with patch.object(target,'logits',return_value=torch.tensor([[-100.,100.]])):
            got,_=r.walk_spec_acceptance(s,ids)
            self.assertEqual(got[:,0].tolist(),[1,1,2])
        r.model._spec.engine.repeat=object()
        self.assertFalse(r._request_is_speculable('one'))
    def test_isolate_generator(self):
        for mode in ('anchor','propose','check'):
            class Mixed:
                def _request_is_speculable(self,k):
                    return False
                def walk_spec_acceptance(self,step,values):
                    # A second sampled row needs the standard vLLM
                    # sampler. It draws for all rows in this batch.
                    for req in self.requests.values():
                        torch.rand(7,generator=req.generator)
                    return values,torch.ones(values.shape[0],dtype=torch.int)
            m=Mixed()
            m.model=N(_spec=spec())
            m.requests={'first':N(sampling_params=params(),generator=torch.Generator().manual_seed(7)),
                        'other':N(sampling_params=params(top_k=8),generator=torch.Generator().manual_seed(11))}
            target.install(Mixed,mode)
            s=N(row_req_ids=list(m.requests),num_valid_drafts=[0,0])
            ids=torch.tensor([[1],[0]])
            with patch.object(target,'logits',return_value=torch.tensor([[-100.,100.]])):
                got,_=m.walk_spec_acceptance(s,ids)
                self.assertEqual(got[:,0].tolist(),[1,0])
            first=torch.Generator().manual_seed(7)
            torch.rand((),dtype=torch.float64,generator=first)
            other=torch.Generator().manual_seed(11)
            torch.rand(7,generator=other)
            self.assertTrue(torch.equal(m.requests['first'].generator.get_state(),first.get_state()))
            self.assertTrue(torch.equal(m.requests['other'].generator.get_state(),other.get_state()))
            self.assertEqual(m._request_is_speculable('first'),mode!='anchor')
    def test_anchor_order(self):
        from tt import target_words
        s=spec()
        e=s.engine
        e.model=N(sample_lookup=N(score=np.arange(128,dtype=np.float32),width=10))
        e.sample_rows={k:np.full((2,32),k,dtype=np.uint16) for k in range(e.batch)}
        for arr in e.sample_rows.values():arr[1]=7
        logits=target_words.anchor_targets(s,3)
        self.assertEqual(logits.shape,(3,1,10))
        self.assertEqual(logits[:,0,4].tolist(),[2.,0.,1.])
        e.live[0]=0
        self.assertRaises(RuntimeError,target_words.anchor_targets,s,3)

if __name__=="__main__":unittest.main()
