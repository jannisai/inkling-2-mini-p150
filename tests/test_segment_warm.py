# SPDX-License-Identifier: MIT
import unittest
from tt.prefill_buckets import pooled_bands


class Segment(unittest.TestCase):
    def test_middle_window(self):
        sizes = (128,512,1024,2048,4096,8192)
        self.assertEqual(pooled_bands(sizes,1048576,32768,segmented=True),
                         ((16384,sizes),(32768,sizes)))
        self.assertEqual(pooled_bands(sizes,1048576,32768), ((32768,sizes),))
        self.assertEqual(pooled_bands(sizes,17408,32768,segmented=True),
                         ((16384,sizes[:3]),))
        self.assertEqual(pooled_bands(sizes,16384,16384,segmented=True),())
        self.assertEqual(pooled_bands(sizes,25000,16384,segmented=True),
                         ((16384,sizes),))
        self.assertEqual(pooled_bands((128,4096,16384),65536,32768,segmented=True),
                         ((32768,(128,4096,16384)),))
