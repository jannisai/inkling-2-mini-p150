"""Page ownership and resident bytes for the private one-slot sliding cache."""
import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("long_context", Path(__file__).resolve().parents[1] / "tt/long_context.py")
mapping = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mapping)


class TestLocalPages(unittest.TestCase):
    def test_fixed_shape_ring_matches_cropped_writes(self):
        for bucket in (128, 512, 1024, 1536, 2048, 3072, 4096):
            for valid in range(1, bucket + 1):
                table = mapping.replay_ring_pages(0, valid, bucket, 64, 17)
                self.assertEqual(len(table), bucket // 64)
                end = (valid + 63) // 64
                out = {i: page for i, page in enumerate(table) if page != -1}
                self.assertEqual(out, {i: i % 17 for i in range(max(0, end - 17), end)})
                self.assertEqual(len(out), len(set(out.values())))

    def test_visible_tokens_keep_their_pages(self):
        for page_count in (17, 33):
            with self.subTest(page_count=page_count):
                self.check_visible_tokens(page_count)

    def check_visible_tokens(self, page_count):
        page_size, window = 64, 1024
        positions = (0, 63, 64, 1023, 2047, 2111, 2112, 2113, 8192, 32767, 1048575)
        for position in positions:
            local, pages = mapping.decode_pages(position, page_size, page_count)
            self.assertEqual(sorted(pages), list(range(page_count)))
            for token in range(max(0, position-window+1), position+1):
                mapped, offset = divmod(local-(position-token), page_size)
                self.assertGreaterEqual(mapped, 0)
                self.assertEqual((pages[mapped], offset), ((token//page_size)%page_count, token%page_size))

    def test_padded_continuation_preserves_live_history(self):
        block, window, ring = 64, 1024, 17
        start = 8192
        for valid, size in ((1, 128), (64, 128), (65, 128), (129, 512),
                            (513, 2048), (1088, 2048), (2041, 2048)):
            with self.subTest(valid=valid, size=size):
                memory = {i % ring: i for i in range(start // block)}
                pages, crop = mapping.prefill_ring_pages(start, valid, size, block, ring)
                first = crop[0] // block if crop else 0
                for i, p in enumerate(pages, first):
                    if p != -1:
                        memory[p] = start // block + i
                end = start + valid
                for logical in range(max(0, end-window) // block, (end+block-1) // block):
                    self.assertEqual(memory[logical % ring], logical)
                self.assertEqual(sum(p >= 0 for p in pages), min(ring, (valid + block - 1) // block))
