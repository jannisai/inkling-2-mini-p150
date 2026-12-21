# SPDX-License-Identifier: MIT
"""Schedule invariants for the compact prefill head groups."""
import importlib.util
from pathlib import Path

import pytest


path = Path(__file__).resolve().parents[1] / "tt/kernels/band_sdpa/initial_plan.py"
spec = importlib.util.spec_from_file_location("inkling_band_plan", path)
plan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan)


@pytest.mark.parametrize("rows", [512, 1024, 1536, 2048, 3072, 4096, 8192])
def test_sliding_ranges_cover_global_queries(rows):
    heads = plan.sliding_band_heads(rows, 24, 1024)
    assert 1 <= heads <= 24 and 24 % heads == 0
    assert heads * rows * 1152 * 2 <= 54 * 1024**2
    for start in range(0, 24, heads):
        assert all(h % heads == h - start for h in range(start, start + heads))
    chunks = rows // 256
    for cores in (1, 64, 110):
        scheduled = []
        for head in range(0, 24, heads):
            n, remainder = divmod(chunks * heads, cores)
            for worker in range(cores):
                first = head * chunks + worker * n + min(worker, remainder)
                scheduled.extend(range(first, first + n + (worker < remainder)))
        assert scheduled == list(range(24 * chunks))


def test_other_shapes_retain_original_program():
    for args in ((0, 24, 1024), (128, 24, 1024), (4096, 24, 0), (4096, 8, 1024),
                 (16384, 24, 1024), (2048, 24, 2048)):
        assert plan.sliding_band_heads(*args) == 0


def test_measured_segment_and_write_choices():
    assert plan.local_sliding_range(8192, 4096)
    assert plan.local_sliding_range(4096, 4096)
    assert not plan.local_sliding_range(8192, 2048)
    assert not plan.local_sliding_range(4096, 2048)
    assert not plan.local_sliding_range(16384, 4096)
    for rows in (512, 1024, 1536, 2048, 3072, 4096, 8192):
        assert plan.split_projection(rows, local=True)
        assert plan.split_projection(rows, local=False) == (rows <= 2048)
    for rows in (128, 256, 384, 7168, 16384):
        assert not plan.split_projection(rows, local=True)
        assert not plan.split_projection(rows, local=False)


def test_temporary_key_value_storage():
    for n in (1024, 1536, 2048, 3072, 4096):
        for h in (0, 512, 1024):
            assert plan.local_kv_chunk(n, h, (24, 8, 128, 1024), (11, 10), (256, 128))
            banks = 110
            tiles = (n + h + 128) // 32 * 8 * 4
            assert 2 * ((tiles + banks - 1) // banks) * 2048 <= 192 * 1024
    args = [4096, 1024, (24, 8, 128, 1024), (11, 10), (256, 128)]
    for index, value in [(0, 512), (0, 8192), (1, 64), (1, 1152), (2, (24, 8, 128, 0)),
                         (3, (10, 10)), (4, (512, 128)), (4, (256, 256))]:
        inputs = args.copy()
        inputs[index] = value
        assert not plan.local_kv_chunk(*inputs)


def test_strided_ranges_cover_each_head_once():
    # Q and result have 4 width tiles. The relative tensor has only one.
    for cols in (1, 4):
        covered = []
        for first in (0, 4096):
            origin, gap = plan.parent_tiles(first, 4096, 8192)
            for head in range(24):
                start = (128*head + origin + head*gap)*cols
                expected = (head*256 + first//32)*cols
                assert start == expected
                covered.extend(range(start, start+128*cols))
        assert sorted(covered) == list(range(24*256*cols))


@pytest.mark.parametrize("args", [(-32, 4096, 8192), (1, 4096, 8192), (0, 33, 8192),
                                  (0, 0, 8192), (0, 4096, 8193), (4128, 4096, 8192),
                                  (0, 8192, 8192)])
def test_bad_strided_offsets(args):
    with pytest.raises(ValueError):
        plan.parent_tiles(*args)


def test_bind_parent_keeps_independent_argument_indices():
    from types import SimpleNamespace

    def kernel(name, n):
        return SimpleNamespace(kernel_source=name, defines=[("old", "1")],
                               common_runtime_args=list(range(n)))
    reader = kernel("/tmp/reader.cpp", 4)
    writer = kernel("ttnn/writer_interleaved.cpp", 1)
    compute = kernel("compute.cpp", 0)
    desc = SimpleNamespace(kernels=[reader, compute, writer])
    plan.bind_parent(desc, "/prompt_writer.cpp", 4096, 4096, 8192)
    for k, n in ((reader, 4), (writer, 1)):
        assert k.common_runtime_args == [*range(n), 128]
        assert dict(k.defines) == {"old":"1", "INK_PARENT_GAP":"128", "INK_PARENT_ARG":str(n)}
    assert compute.common_runtime_args == []
    assert compute.defines == [("old", "1")]
    assert reader.kernel_source == "/tmp/reader.cpp"
    assert writer.kernel_source == "/prompt_writer.cpp"
