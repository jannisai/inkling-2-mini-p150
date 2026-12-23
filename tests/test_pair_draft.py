# SPDX-License-Identifier: MIT
"""Enumeration tests for the two-ID DSpark correction path."""
import os
import math
from pathlib import Path
import tempfile,subprocess,unittest
from types import SimpleNamespace as N
import numpy as np
import torch
from tt import pair_draft as p, target_words as words, sample_target as st

class Pair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.lib = Path(temp.name) / '_target_cdf.so'
        src = Path(words.__file__).with_name('target_cdf.cpp')
        subprocess.run(['c++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-fPIC','-shared',
                        str(src),'-o',str(cls.lib)],check=True)
    def table(self,n):
        return words.Lookup(np.zeros(65536,np.float32),n,self.lib)
    def test_exact_pmf(self):
        # Evaluate both proposal branches, with deterministic midpoint
        # integration over the independent acceptance or residual variate.
        for weights in ([2,3,3],[2,5,1],[7,1,0],[4,4,0],[0,2,6],[1,1,6]):
            for first in (2,3,4):
                lut=self.table(3)
                lut.mass[:3]=weights
                row=np.arange(32,dtype=np.uint16)
                prob=first/4
                y=np.zeros(3)
                hit=0
                n=2520
                for candidate,q in ((0,prob),(1,1-prob)):
                    if q==0:continue
                    result=np.array([lut.coupled(row,(j+.5)/n,(0,1,prob),candidate)for j in range(n)])
                    y+=np.bincount(result,minlength=3)*q/n
                    hit+=np.mean(result==candidate)*q
                np.testing.assert_allclose(y,np.array(weights)/8,atol=.0004)
                self.assertAlmostEqual(hit,min(prob,weights[0]/8)+min(1-prob,weights[1]/8),delta=.0004)
    def test_widths(self):
        seed=np.random.default_rng(42)
        for width in [2,257,511,8193,200058]:
            lut=self.table(width)
            row=seed.integers(0,65536,lut.pitch,dtype=np.uint16)
            lut.mass[:]=np.exp(seed.normal(0,2,size=65536))
            mass=lut.mass[row[:width]]
            mass=mass/mass.sum()
            for a,b,q1 in [(0,width-1,0.5),(width-1,0,0.75),(width//2,0,1.)]:
                q=np.zeros(width)
                q[a]=q1
                q[b]=1-q1
                residual=np.maximum(mass-q,0.)
                cdf=np.cumsum(residual)
                for token in (a,b):
                    if q[token]==0:continue
                    beta=min(1.,mass[token]/q[token])
                    for u in [0.,1.e-3,.6,.999999,*seed.random(4)]:
                        wanted=token if u<beta else cdf.searchsorted(cdf[-1]*(u-beta)/(1-beta),side='right')
                        self.assertEqual(lut.coupled(row,u,(a,b,q1),token),wanted)
    def test_scheduling(self):
        class Engine:
            def _publish_draft(self,name,ids):
                self.ids=list(ids)
        r=Engine()
        e=N(model=N(V=100),paired_offer=[(11,12,1.,1.),(3,5,2.,0.)])
        r.model=N(_spec=N(engine=e))
        eligible=N(sampling_params=N(seed=6))
        r.requests={'A':eligible,'B':N()}
        p.publish_class(Engine,lambda r,k:k=='A','enable')
        r._publish_draft('A',[11,3])
        self.assertIn(r.ids[0],(11,12))
        self.assertIn(r.ids[1],(3,5))
        s=N(row_req_ids=['B','A'],draft_token_ids=torch.tensor([[0,0],r.ids]))
        self.assertEqual(p.submitted(r,s,{1:2}),{1:[(11,12,.5)]})
        self.assertEqual(p.submitted(r,s,{1:2}),{})
        r._publish_draft('B',[9])
        self.assertEqual(r.ids,[9])
        e.paired_offer=[(11,12,1.,1.)]
        r._publish_draft('A',[11])
        r.requests['A']=N(sampling_params=N(seed=6))
        self.assertEqual(p.submitted(r,s,{1:2}),{})
    def test_stops_at_first_rejection(self):
        lut=self.table(3)
        lut.mass[:3]=[1,2,5]
        row=np.arange(32,dtype=np.uint16)
        step=N(num_valid_drafts=[2],draft_token_ids=torch.tensor([[0,1]]))
        draws=iter([.9])
        got=st.choose(step,torch.tensor([[2,2,2]]),{0:3},[row]*3,lambda i:next(draws),False,lut,
                      {0:[(0,1,.5),(1,2,.75)]})
        self.assertEqual(got[0,0],2)
        for v in [(1,1,0.,0.),(1,8,2.,float('nan')),(1,2,0.,1.)]:
            self.assertRaises(RuntimeError,p.distribution,[v],1,100)
if __name__=='__main__':unittest.main()
