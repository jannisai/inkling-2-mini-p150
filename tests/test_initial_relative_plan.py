# SPDX-License-Identifier: MIT
"""Prove that initial attention never asks for a skipped relative column."""
import runpy
from pathlib import Path

plan_helpers = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  "tt/kernels/band_sdpa/initial_plan.py"))
bands = plan_helpers["bands_for_prefix"]
sliding_band_heads = plan_helpers["sliding_band_heads"]


def test_continuation_independent_of_key_order():
    plan = plan_helpers["continuation_query"]
    for start, k, expected in (
        (8192, 64, {128: 64, 1024: 256, 2048: 512, 4096: 256}),
        (32768, 128, {256: 128, 512: 128, 1024: 256, 4096: 512}),
    ):
        for rows in (128, 256, 512, 1024, 1536, 2048, 3072, 4096, 8192):
            q = plan(rows, start, k)
            assert q == expected.get(rows, 0)
            assert not q or (q % 32 == 0 and rows % q == 0)
            for skip in (0, start+128, 262144):
                assert not plan(rows, skip, k)
            assert not plan(rows, start, 192-k)


def test_initial_assignment():
    for n in (128, 256, 512, 1024, 1536, 2048, 3072, 4096, 8192):
        rows, heads, cols = n // 32, 24, 36
        for strip in (2, 4, 6):
            plan = list(bands(rows, heads, cols, strip, 110))
            assert len(plan) <= 110
            visits = set()
            for col, skip, first, end in plan:
                assert first < end
                for job in range(first, end):
                    # Map a compact job back to its projected head and query.
                    index = job + (job // (rows-skip) + 1) * skip
                    assert 0 <= index < rows*heads
                    assert (index, col) not in visits
                    visits.add((index, col))
            for index in range(rows*heads):
                # Check all mask tile IDs of ttnn.patch, including both sentinels.
                q = index % rows
                for col in [0, cols-1, cols-2, *range(1, min(q+2, cols-2))]:
                    assert (index, col//strip*strip) in visits


def test_fixed_halves_cover_each_live_face_once():
    for n in (512, 1024, 1536, 2048, 3072, 4096, 8192):
        rows, cols, strip = n // 32, 36, 6
        for heads in {24, sliding_band_heads(n, 24, 1024)}:
            plan = list(bands(rows, heads, cols, strip, 55, fold=2))
            assert 2 * len(plan) <= 110
            visits = set()
            for col, skip, first, end in plan:
                assert first < end
                for job in range(first, end):
                    pair = job + (job // (rows // 2 - skip) + 1) * skip
                    for tile in (2 * pair, 2 * pair + 1):
                        assert tile // rows == pair // (rows // 2)
                        assert tile < rows * heads
                        for half in (0, 1):
                            key = tile, col, half
                            assert key not in visits
                            visits.add(key)
            for tile in range(rows * heads):
                required = {0, cols-1, cols-2, *range(1, min(tile % rows + 2, cols-2))}
                for col in required:
                    for half in (0, 1):
                        assert (tile, col // strip * strip, half) in visits
