# SPDX-License-Identifier: MIT
"""No P150 needed. Compare each speculative row with a sequential oracle."""
from collections import Counter
import random
import unittest
from tt.repeat_policy import RepeatHistory


def oracle(h, size):
    short=max(7,size//2-1)
    long=size-1
    norm=RepeatHistory.NORMAL
    if len(h)<short or any(x>=norm for x in h[-short:]):
        return ()
    out=[]
    cnt=Counter()
    for pos in range(len(h)-1,max(short-1,len(h)-RepeatHistory.WINDOW-1),-1):
        if h[pos]>=norm or h[pos-short:pos]!=h[-short:]:
            continue
        token=h[pos]
        cnt[token]+=1
        if token in out:
            continue
        if (cnt[token]>=2 or (pos>=long and all(x<norm for x in h[-long:]) and h[pos-long:pos]==h[-long:])):
            out.append(token)
        if len(out)==12:break
    return tuple(out)


class TestRepetition(unittest.TestCase):
    def test_allowed_first_and_repeated(self):
        h=RepeatHistory(24)
        h.extend(list(range(24))+list(range(22)))
        self.assertEqual(h.preview([22]),[(23,)])
        self.assertEqual(h.preview([796]),[()])
        self.assertEqual(h.preview([22]),[(23,)])
        h.reset()
        self.assertEqual(h.preview([22]),[()])
    def test_short_rule(self):
        h=RepeatHistory(24)
        h.extend([1,2,3]*4)
        self.assertEqual(h.preview([1]),[()])
        self.assertEqual(h.preview([1,2,3,1,2]),[(),(),(),(),(3,)])
    def test_structural_tokens(self):
        h=RepeatHistory()
        h.extend([24]*42)
        self.assertEqual(h.preview([200010,200001,200004,24]),[(),(),(),()])
        h.reset()
        h.extend((list(range(23))+[200010])*4+list(range(22)))
        self.assertEqual(h.preview([22]),[()])
    def test_multiple_continuations(self):
        h=RepeatHistory(24)
        for t in (64,65,66):
            h.extend(list(range(23))+[t])
        h.extend(list(range(22)))
        self.assertEqual(h.preview([22]),[(66,65,64)])
    def test_rejected_offers_and_swaps(self):
        a,b=RepeatHistory(),RepeatHistory()
        a.extend(list(range(24))+list(range(19)))
        before=a.text.copy()
        preview=a.preview([19,20,21,22,777,678,121,99])
        self.assertEqual(preview[3],(23,))
        self.assertEqual(a.text,before)
        a.extend([19,20])
        slots=[b,a]
        self.assertEqual(slots[1].preview([21,22])[-1],(23,))
        self.assertEqual(slots[0].preview([21,22])[-1],())
        self.assertNotIn(777,a.text)
    def test_matches_naive(self):
        rng=random.Random(2226)
        for size in (16,20,24,32,64):
            h=RepeatHistory(size)
            full=[]
            for _ in range(90):
                if len(full)>60 and rng.random()<.7:
                    i=rng.randrange(0,len(full)-48)
                    sub=full[i:i+rng.randint(10,48)]
                else:
                    sub=[rng.randint(0,12) for _ in range(rng.randrange(5,19))]
                if rng.random()<.2:sub.append(200010)
                while sub:
                    row=sub[:rng.randint(1,8)]
                    first=full+row
                    expected=[oracle(first[:len(full)+t+1],size) for t in range(len(row))]
                    self.assertEqual(h.preview(row),expected)
                    keep=rng.randint(1,len(row))
                    h.extend(row[:keep])
                    full.extend(row[:keep])
                    sub=sub[keep:]
    def test_bound(self):
        h=RepeatHistory()
        for i in range(4000):
            h.extend(list(range(8)))
        self.assertLessEqual(len(h.text),2*h.WINDOW)
        self.assertEqual(h.preview([0,1,2]),[(1,),(2,),(3,)])
        with self.assertRaises(ValueError):
            h.preview(list(range(9)))
        with self.assertRaises(ValueError):
            RepeatHistory(4)
