# SPDX-License-Identifier: MIT
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from tt.pool_prefix import Plan, PoolPrefix, capacity_for, physical_pages, plan


class PrefixPlans(unittest.TestCase):
    def test_geometry(self):
        args = dict(pooled=True, packed=True, scheduled=False, images=False,
                    chunk=4096, context=262144)
        for value in (0, 4096, 65536, 131072):
            self.assertEqual(value, capacity_for(value, **args))
        for value in (-4096, 16, 4097, 135168):
            with self.assertRaises(ValueError):
                capacity_for(value, **args)
        for key, value in dict(pooled=False, packed=False, scheduled=True,
                               images=True, chunk=8192, context=4096).items():
            with self.assertRaises(ValueError):
                capacity_for(4096, **{**args, key:value})

    def test_only_at_complete_chunks_before_live_suffix(self):
        tokens = torch.arange(26000)
        for n, limit in [(1, 0), (4096, 0), (4097, 4096), (8192, 4096),
                         (9217, 8192), (24000, 12288)]:
            result = plan(tokens[:n], None, 4096, 12288)
            self.assertEqual(Plan(0, limit), result)
            result = plan(tokens[:n], tokens[:limit] if limit else None, 4096, 12288)
            self.assertEqual(Plan(limit, 0), result)
        self.assertEqual(plan(tokens, tokens[:4096], 4096, 12288), Plan(4096, 12288))
        self.assertEqual(plan(tokens[:8192], tokens[:8192], 4096, 12288), Plan(0,4096))
        for pos in [0, 4095, 4096, 8191, 8192]:
            other = tokens.clone()
            other[pos] = -1
            result = plan(other[:8450], tokens[:8192], 4096, 12288)
            self.assertEqual(result, Plan(0,8192) if pos < 8192 else Plan(8192,0))

    def test_live_page_ownership(self):
        self.assertEqual(physical_pages(torch.tensor([4, 0, 8, 7]), 9), [4, 0, 8, 7])
        for pages in ([], [3, 3], [-1], [9], [25]):
            with self.assertRaises(ValueError):
                physical_pages(torch.tensor(pages), 9)

    def test_copy_between_slots_and_rebuild_suffix(self):
        engine = SimpleNamespace(slots=[object() for _ in range(16)], draft=SimpleNamespace(lengths=[9]*16),
                                 model=SimpleNamespace(max_num_blocks=128), match=8, matches=[None]*16)
        engine.draft.lengths[3] = 4096
        prefix = PoolPrefix.__new__(PoolPrefix)
        prefix.capacity, prefix.chunk, prefix.block = 8192, 4096, 64
        prefix.key, prefix.hits, prefix.saves, prefix.tokens = None, 0, 0, 0
        prefix.spec = SimpleNamespace(engine=engine, submitted=[3])
        prefix.progress = False
        prefix._transfer = Mock()
        ids = torch.arange(4176, dtype=torch.int32)
        pages = torch.arange(66)
        prefix.capture(engine.slots[3], ids, pages, 4096)
        prefix._transfer.assert_called_once_with(3, list(range(64)), restore=False)
        ids[0] = -2
        self.assertEqual(int(prefix.key[0]), 0)
        self.assertEqual(prefix.begin(engine.slots[9], ids, pages.flip(0)), Plan(0, 4096))
        self.assertEqual(engine.draft.lengths[9], 9)
        ids[0] = 0
        ids[4097] = -2
        self.assertEqual(prefix.begin(engine.slots[9], ids, pages.flip(0)), Plan(4096, 0))
        prefix._transfer.assert_called_with(9, pages.flip(0).tolist()[:64], restore=True)
        self.assertEqual(engine.matches[9].history, list(range(4096)))
        self.assertEqual(engine.draft.lengths[9], 4096)
        self.assertEqual(engine.draft.lengths[5], 9)
        self.assertIsNone(engine.matches[5])
        self.assertEqual(prefix.spec.submitted, [3, 9])
        with self.assertRaises(ValueError):
            prefix.begin(engine.slots[9], ids, pages)
        with self.assertRaises(ValueError):
            prefix.begin(engine.slots[8], ids, pages[:-1])
        with self.assertRaises(ValueError):
            prefix.capture(engine.slots[8], ids, pages, 4096)
        with self.assertRaises(ValueError):
            prefix.capture(engine.slots[3], ids[:4096], pages, 4096)
        prefix._transfer.side_effect = RuntimeError("injected transfer failure")
        with self.assertRaisesRegex(RuntimeError, "transfer failure"):
            prefix.capture(engine.slots[3], ids, pages, 4096)
        self.assertIsNone(prefix.key)
