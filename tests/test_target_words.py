# SPDX-License-Identifier: MIT
"""BF16 target serialization, distribution, tie breaking and physical slot checks."""
import math
from pathlib import Path
import tempfile
import subprocess
import unittest
from types import SimpleNamespace as N
import numpy as np
import torch
from tt import target_words, sample_target

class Words(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.lib = Path(temp.name) / '_target_cdf.so'
        src = Path(target_words.__file__).with_name('target_cdf.cpp')
        subprocess.run(['c++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-fPIC','-shared',
                        str(src),'-o',str(cls.lib)],check=True)
    def table(self,width):
        measured=np.random.default_rng(42).standard_normal(65536,dtype=np.float32)*4
        return target_words.Lookup(measured,width,self.lib)
    def test_numeric(self):
        rng=np.random.default_rng(99)
        for width in (1,2,63,255,256,257,200058):
            lut=self.table(width)
            words=rng.integers(0,65536,(3,lut.pitch),dtype=np.uint16)
            logits=lut.score[words[:,:width]]
            np.testing.assert_array_equal(lut.winners(words)[:,0],logits.argmax(1))
            for w,row in zip(words,logits):
                for u in (0.,.0004,.88,.99,*rng.uniform(size=12)):
                    self.assertEqual(lut.draw(w,u),sample_target.sample(row,u))
                for u in (-1.,1.,math.nan):
                    self.assertRaises(RuntimeError,lut.draw,w,u)
    def test_flat(self):
        lut=target_words.Lookup(np.zeros(65536),1024,self.lib)
        data=np.arange(1024,dtype=np.uint16).reshape(1,-1)
        self.assertEqual(int(lut.winners(data)[0,0]),0)
        self.assertEqual([lut.draw(data[0],j/1024) for j in range(1024)],list(range(1024)))
        self.assertEqual(lut.draw(data[0],math.nextafter(1.,0.)),1023)
    def test_physical(self):
        lut=self.table(95)
        tx=np.arange(6*96,dtype=np.uint16).reshape(6,96)
        tx[:,95]=lut.score.argmax()
        engine=N(batch=3,live=[2,2,1],model=N(sample_lookup=lut),pending=True,sample_rows={})
        inp=torch.from_numpy(tx.view('i2')).view(torch.bfloat16)
        ids=target_words.ingest(engine,[inp[:4],inp[4:]],0,2)
        np.testing.assert_array_equal(ids.numpy()[:,0],lut.score[tx[:,:95]].argmax(1))
        spec=N(engine=engine,submitted=[2,0,1])
        adapter=N(_spec=spec)
        expected=tx[[4,0,1,2,3]]
        def oracle(_adapter,_picked):
            return torch.from_numpy(lut.score[expected[:,:95]])
        picked={0:1,1:2,2:2}
        rows,table=target_words.verified(adapter,picked,oracle,True)
        np.testing.assert_array_equal(rows,expected)
        self.assertIs(table,lut)
        self.assertEqual(engine.checked_logits,95*5)
        spec.submitted[0]=0
        self.assertRaises(RuntimeError,target_words.verified,adapter,picked,oracle,False)
        spec.submitted[0]=2
        engine.sample_rows.clear()
        self.assertRaises(RuntimeError,target_words.verified,adapter,picked,oracle,False)
    def test_geometry(self):
        lut=self.table(51)
        self.assertRaises(ValueError,lut.winners,np.zeros((3,51),dtype=np.uint16))
        self.assertRaises(ValueError,lut.winners,np.zeros((33,64),dtype=np.uint16))
        self.assertRaises(ValueError,lut.draw,np.zeros(128,dtype=np.uint16)[::2],0.5)
        self.assertRaises(ValueError,lut.draw,np.zeros(64,dtype=np.int32),0.5)
        self.assertRaises(ValueError,target_words.Lookup,np.full(65536,np.inf),128,self.lib)
if __name__=='__main__':unittest.main()
