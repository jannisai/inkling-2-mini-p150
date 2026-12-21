# SPDX-License-Identifier: MIT
"""Bounded DSpark rotation page. No TT runtime or checkpoint needed."""
import unittest
import torch

from tt.kernels.draft_angles import DraftAngles, PAGE, PAD, angles


class DraftPage(unittest.TestCase):
    def test_rollover_jump_and_reset(self):
        freq = 10000.0 ** (-torch.arange(0,128,2, dtype=torch.float32)/128)
        n = 1048576
        page = DraftAngles(n,freq)
        data = [angles(freq,0,PAGE)]
        for position in (0,1,PAGE-1,PAGE,PAGE+1, 65534, 65536, 1048575,n,2):
            lo = page.select(position,data.append)
            # Verify the maximum context and eight queries, including overlap.
            start = position-lo
            self.assertTrue(0 <= start <= PAGE)
            x = data[-1][start:start+16]
            theta = torch.arange(position,position+16)[:,None]*freq
            full = torch.cat([theta.cos().repeat(1,2),theta.sin().repeat(1,2)],dim=1)
            self.assertTrue(torch.equal(x,full))
        self.assertEqual(len(data),6)
        self.assertEqual(tuple(data[-1].shape),(PAGE+PAD,256))

    def test_upload_failure_does_not_move_cursor(self):
        a = DraftAngles(PAGE*2,torch.ones(64))
        def fail(_):
            raise RuntimeError("interrupted")
        with self.assertRaises(RuntimeError):
            a.select(PAGE,fail)
        self.assertEqual(a.base,0)
        with self.assertRaises(ValueError):
            a.select(-1,fail)
        with self.assertRaises(ValueError):
            a.select(PAGE*2+1,fail)
