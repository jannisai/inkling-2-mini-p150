# SPDX-License-Identifier: MIT
"""Host checks for proposals taken only from a single committed sequence."""
import random
import unittest

from tt.verified_suffix import SuffixIndex


class SuffixTests(unittest.TestCase):
    def test_refresh_and_rollback(self):
        r = SuffixIndex(4)
        r.extend([1,2,3,4,5,6])
        r.extend([1,2,3])
        self.assertEqual(r.predict(4,3),[5,6,1])
        self.assertEqual(r.predict(5,3),[])
        self.assertEqual(r.predict(4,3),[5,6,1])
        self.assertEqual(r.history,[1,2,3,4,5,6,1,2,3])
        self.assertEqual(SuffixIndex(4).predict(4,3),[])

    def test_overlapping(self):
        x=SuffixIndex(7)
        x.extend([0,1]*4)
        self.assertEqual(x.predict(0,6),[1,0,1,0,1,0])
        self.assertEqual(x.predict(0,0),[])
        y=SuffixIndex(4)
        y.extend([10]*4)
        self.assertEqual(y.predict(10,3),[10]*3)

    def test_longer_first(self):
        x=SuffixIndex(4)
        x.extend([5,6,7,8,9,4,3,0,6,7,8,9,2,1,5,6,7,8])
        self.assertEqual(x.predict(9,2),[4,3])

    def test_history_bound_and_incremental_extends(self):
        # Only the oldest candidate matches the five-token suffix. The
        # final anchor is offered but has not entered the committed text.
        for intervening in (15, 16):
            seq = [10, 1, 2, 3, 4, 99] + [8, 1, 2, 3, 4, 77] * intervening + [10, 1, 2, 3]
            for block in (1, 3, 8, 128):
                seen = SuffixIndex(5)
                for start in range(0, len(seq), block):
                    seen.extend(iter(seq[start:start + block]))
                    seen.extend([])
                self.assertEqual(seen.predict(4, 1), [99] if intervening == 15 else [])
                self.assertEqual(seen.history, seq)

    def test_random_vs_naive(self):
        rng=random.Random(145)
        for minimum in (4,5,8,16,64):
            seen=SuffixIndex(minimum)
            seq=[]
            for _ in range(512):
                anchor=rng.randrange(2)
                extended=seq+[anchor]
                longest,chosen=minimum-1,None
                ends = [j for j in range(4, len(seq)+1) if seq[j-4:j] == extended[-4:]]
                for end in reversed(ends[-16:]):
                    for k in range(min(64,end),longest,-1):
                        if seq[end-k:end]==extended[-k:]:
                            longest,chosen=k,end
                            break
                expected=[] if chosen is None else (extended[chosen:]*3)[:3]
                self.assertEqual(seen.predict(anchor,3),expected)
                seq.append(anchor)
                seen.extend([anchor])


if __name__=="__main__":
    unittest.main()
