# SPDX-License-Identifier: MIT
"""Unoptimized sliding-window oracle for the adaptive guard."""
import random
import unittest
from tt.token_recovery import AdaptiveHistory as History


def reference(h, ngram):
    n = len(h)
    roles = []
    marks = []
    kind = History.TEXT
    start = 0
    for i, t in enumerate(h):
        if t >= History.NORMAL:
            start = i+1
        if t in History.KINDS:
            kind = t
        roles.append(kind)
        marks.append(start)

    def candidates(end):
        if end - marks[end-1] < 3:
            return []
        pool = []
        prefix = h[end-3:end]
        for j in range(end-1,max(2,end-8193),-1):
            if (h[j] < History.NORMAL and roles[j] == roles[end-1]
                    and h[j-3:j] == prefix):
                pool.append(j)
                if len(pool) == 32:
                    break
        return pool

    if n-start < 3:
        return ()
    hits = []
    level = 0
    active = False
    for i in range(max(start+3,n-256),n):
        prior = candidates(i)
        if i >= n-128 and any(h[j]==h[i] for j in prior):
            level += 1
        if i-start>=7 and any(j>=7 and h[j-7:j+1]==h[i-7:i+1] for j in prior):
            hits.append(i)
            if i>=n-129 and len(hits)>=ngram and i-hits[-ngram]<128:
                active = True
    if active:
        big,small = (4,4) if level>=64 else (5,4) if level>=40 else (7,5)
    else:
        return ()
    ans = []
    counts = {}
    for j in candidates(n):
        if n-start < small-1 or j < small-1 or h[1-small:] != h[j-small+1:j]:
            continue
        t = h[j]
        counts[t] = counts.get(t,0)+1
        exact = n-start >= big-1 and j >= big-1 and h[1-big:]==h[j-big+1:j]
        if (exact or counts[t]>=2) and t not in ans:
            ans.append(t)
            if len(ans)==12:
                break
    return tuple(ans)


class TestAdaptive(unittest.TestCase):
    def test_replay_and_structure(self):
        for size in (16,24,64):
            state = History(size)
            copy = list(range(size))
            state.extend([200008] + copy + [200010,200001,200004] + copy[:-2])
            self.assertEqual(state.preview([size-2]), [()])
            self.assertEqual(state.kind, 200004)
            self.assertEqual(state.preview([size-2,200008,200010]), [(),(),()])
            self.assertEqual(state.kind, 200004)
            state.extend(copy[-2:] + copy[:-2])
            # A second local copy alone should not trigger a response.
            self.assertEqual(state.preview([size-2]), [()])
            state.extend([size-2,size-1] + copy*7 + copy[:-2])
            self.assertEqual(state.preview([size-2]), [(size-1,)])
            state.reset()
            self.assertFalse(state.preview([size-2])[0])
            self.assertRaises(ValueError, state.preview, list(range(9)))

    def test_no_intervention_on_shared_short_templates(self):
        state=History(64)
        for i in range(250):
            phrase = [1,2,3,4,5,6,7,8,9,10,i+300]
            self.assertTrue(all(not v for v in state.preview(phrase[:8])))
            state.extend(phrase)
        self.assertEqual(state.until,0)

    def test_isolated_second_copy(self):
        s = History(64)
        source = list(range(30))
        s.extend(source)
        for t in source[:-1]:
            self.assertEqual(s.preview([t]),[()])
            s.extend([t])

    def test_drought_releases(self):
        s=History(64)
        s.extend([2,4,6,8]*45)
        self.assertEqual(s.preview([2]),[(4,)])
        s.extend(list(range(90,290)))
        self.assertEqual(s.preview([2,4,6,8,2]),[()]*5)

    def test_channel_boundary_ends_recovery(self):
        state=History()
        state.extend([200008]+[4,5,6,7]*42)
        self.assertGreater(state.until,len(state.text))
        before=state.until
        self.assertEqual(state.preview([200004,4,5,6,7]),[()]*5)
        self.assertEqual(before,state.until)
        state.extend([200004])
        self.assertEqual(state.until,0)
        self.assertEqual(state.preview([4,5,6,7,4,5,6,7]),[()]*8)

    def test_structured_reuse(self):
        # Repeated headers with varying values are legitimate in a series
        # of records or functions, including after a verifier rollback.
        body = [t for i in range(19) for t in (*range(29), i+701)]
        for begin in ((68790,), (158841,), (58,), (90,), (198, 196989),
                      (196983,), (200049,91), (200057,91)):
            s = History()
            s.extend([History.TEXT, *begin, *body])
            self.assertEqual(s.until, 0)
            self.assertFalse(any(s.preview(list(range(8)))))
            # An actual cycle in the same format still activates recovery.
            s.extend([4,3,2,1]*45)
            self.assertEqual(s.preview([4,3,2]), [(3,), (2,), (1,)])
            self.assertTrue(s.styles[-1] in (s.FENCE,s.DATA))
            s.extend([History.TEXT]+body)
            self.assertEqual(s.styles[-1],s.PLAIN)
            self.assertGreater(s.until, len(s.text))

    def test_fence_rollback(self):
        s = History()
        s.extend([200008]+[7,4,8,2]*48)
        self.assertEqual(s.preview([7]),[(4,)])
        self.assertEqual(s.preview([68790,1,2,3,4,158841,7]),[()]*7)
        self.assertEqual(s.styles[-1],s.PLAIN)
        self.assertEqual(s.last_data,0)
        self.assertEqual(s.preview([7]),[(4,)])
        s.extend([158841, 1, 2, 3])
        self.assertEqual(s.styles[-1],s.FENCE)
        self.assertEqual(s.until,0)
        s.preview([68790,200004,58,1,2,3])
        self.assertEqual(s.styles[-1],s.FENCE)
        self.assertEqual(s.last_data,len(s.text))
        s.extend([68790,1])
        self.assertEqual(s.styles[-1],s.PLAIN)
        self.assertEqual(len(s.styles),len(s.text)+1)
        s.reset()
        self.assertEqual(s.styles,[s.BEGIN])
        self.assertEqual(s.last_data,0)

    def test_long_code_window(self):
        for first in (68790,58,7):
            s = History()
            s.extend([first])
            for i in range(700):
                s.extend([*range(19),58,*range(7),300+i])
            self.assertLess(len(s.text),16385)
            self.assertEqual(s.styles[-1],{68790:s.FENCE,58:s.DATA,7:s.PLAIN}[first])
            self.assertEqual(s.until >= len(s.text),first==7)
            self.assertEqual(len(s.styles),len(s.text)+1)
            s.extend([History.TEXT,68790])
            s.extend([*range(12),68790,200004,88])
            self.assertEqual(s.styles[-1],s.PLAIN)

    def test_slow_oracle(self):
        rng=random.Random(606022)
        for size in (16,32,64):
            state=History(size)
            text=[]
            for _ in range(39):
                if len(text)>50 and rng.random()<.78:
                    i=rng.randrange(0,len(text)-32)
                    next_tokens=text[i:i+rng.randint(9,32)]
                else:
                    next_tokens=[rng.randrange(4) for _ in range(rng.randint(5,16))]
                if rng.random()<.24:
                    next_tokens.append(rng.choice((200004,200008,200010,200049)))
                if not next_tokens:
                    continue
                pending=next_tokens[:rng.randint(1,8)]
                gold=[reference(text+pending[:j+1],size)for j in range(len(pending))]
                self.assertEqual(state.preview(pending),gold)
                self.assertEqual(state.text,text)
                state.extend(next_tokens)
                text.extend(next_tokens)
            same=[19,36,13,35,13]*40
            state.extend(same)
            text.extend(same)
            proposal=[19,36,13,35,13,19,36,13]
            self.assertEqual(state.preview(proposal),[reference(text+proposal[:i+1],size)for i in range(8)])

    def test_window(self):
        s=History()
        s.extend([200008])
        for i in range(5200):
            s.extend(list(range(8)))
        self.assertLess(len(s.text),16385)
        self.assertEqual(s.kind,200008)
        self.assertEqual(s.preview([0,1,2]),[(1,), (2,), (3,)])
        s.extend([200004]+list(range(7)))
        self.assertEqual(s.preview([7]),[()])
        for t in range(1173):
            s.extend(list(range(10*t+8,10*t+16)))
        self.assertEqual(s.preview(list(range(8))),[()]*8)

if __name__=="__main__":
    unittest.main()
