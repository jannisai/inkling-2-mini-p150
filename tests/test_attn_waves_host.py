"""Position-independent work and exact output addressing for joined prompt groups."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys


def load():
    path = Path(__file__).resolve().parents[1]/"tt/kernels/attn_waves.py"
    spec = importlib.util.spec_from_file_location("waves", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_balanced_and_complete():
    waves = load()
    for width in (1, 2, 3):
        for count in range(width, 33, width):
            for budget in (8, 40, 64, 96, 110, 136):
                for choices in ((5, 3, 2, 1), (6, 5, 4, 3, 2, 1)):
                    def split(size, limit):
                        return next((s for s in choices if size*8*s <= limit), None)
                    groups = waves.plan(count, budget, split, width)
                    assert [r for lo, hi, _ in groups for r in range(lo, hi)] == list(range(count))
                    assert len({s for _, _, s in groups}) == 1
                    for lo, hi, s in groups:
                        assert 0 < (hi-lo)*s*8 <= budget
                        if budget >= width*8:
                            assert lo % width == hi % width == 0
    assert waves.plan(32,110,split,2) == [(0,12,1),(12,22,1),(22,32,1)]


def test_long_capture_only_targets_fixed_global_parts(monkeypatch):
    waves = load()
    row = SimpleNamespace(_workers=lambda dev: (None, 110))
    monkeypatch.setitem(sys.modules, "wave_kernels", SimpleNamespace(attn_row=row))
    monkeypatch.setattr(waves, "__package__", "wave_kernels")
    for name, value in [("POOL_LONG_WAVES", "1"), ("ATTN_WAVES", "joined"),
                        ("ATTN_FULL_PARTS", "6"), ("FULL_NETWORK", "right")]:
        monkeypatch.setenv("INKLING_" + name, value)
    monkeypatch.delenv("INKLING_ATTN_FULL_SPLITS", raising=False)
    assert waves.allow_long()
    monkeypatch.setenv("INKLING_ATTN_FULL_SPLITS", "2")
    assert not waves.allow_long()
    monkeypatch.delenv("INKLING_ATTN_FULL_SPLITS")
    assert waves.busy_history([12288]*4, [1]*4, 4)
    assert not waves.busy_history([12287]*4, [1]*4, 4)
    assert not waves.busy_history([8192, 8192, 8192, 131072], [2, 2, 2, 0], 4)
    calls = []
    kernel = SimpleNamespace(reduction_parts=lambda n: 6, splits=lambda count, limit: 1 if count <= 13 else None)
    def record(data, gate, scale, **kw):
        calls.append((len(data), kw["first_row"], kw["partitions"]))
    kernel.attend_many = record
    def check(n):
        calls.clear()
        rows = [(SimpleNamespace(device=lambda: None),)] * n
        waves.execute(kernel, rows, 0, 1, None)
        return list(calls)
    assert waves.capture_long(check, 3) == [(3, 0, 3)]
    for n in (8, 16, 32):
        baseline = check(n)
        assert waves.capture_long(check, n) == [(4, j, 3) for j in range(0, n, 4)]
        assert check(n) == baseline
    kernel.reduction_parts = lambda n: n
    assert waves.capture_long(check, 8) == [(8, 0, 1)]
    kernel.reduction_parts = lambda n: 6
    try:
        waves.capture_long(lambda: 1 / 0)
    except ZeroDivisionError:
        pass
    assert check(8) == [(8, 0, 1)]


def test_solo_pair_never_shares_tiles_across_a_boundary():
    waves = load()
    widths = (3, 4, 8)
    for width in widths:
        for pos in range(0, 256):
            expected = all((pos + i) // 32 == (pos + i + 1) // 32 for i in range(0, width - 1, 2))
            assert waves.pair_safe(pos, width) == expected
            assert waves.pair_safe(131072 + pos, width) == expected
            assert waves.solo_trace(pos, width, waves.LONG_AT, widths) == (
                "solo-pair" if expected and width == 8 else "solo")
            assert waves.solo_trace(131072 + pos, width, waves.LONG_AT, widths) == (
                "solo-pair" if expected else "solo-long" if width == 8 else "solo")
    assert not waves.pair_safe(-1, 3)
    for width in (0, 1, 2, 5, 6, 7, 9, 16, 32):
        assert not waves.pair_safe(128, width)
    assert waves.solo_trace(131072, 8, None, widths) == "solo"
    assert waves.solo_trace(131072, 8, waves.LONG_AT, ()) == "solo-long"
    assert waves.solo_trace(waves.LONG_AT, 4, waves.LONG_AT, widths) == "solo-pair"
    assert waves.solo_trace(waves.LONG_AT - 2, 4, waves.LONG_AT, widths) == "solo"


def test_paired_capture_is_local_and_requires_fixed_reductions(monkeypatch):
    waves = load()
    config = dict(POOL_LONG_WAVES="1", ATTN_WAVES="joined", ATTN_FULL_PARTS="6",
                  FULL_NETWORK="right", POOL_PAIR_ATTENTION="1", ATTN_TABLE_SHIFTS="1")
    monkeypatch.delenv("INKLING_ATTN_FULL_SPLITS", raising=False)
    for name, value in config.items():
        monkeypatch.setenv("INKLING_" + name, value)
    for name, value in config.items():
        monkeypatch.delenv("INKLING_" + name)
        assert not waves.pair_widths()
        monkeypatch.setenv("INKLING_" + name, value)
    assert waves.pair_widths() == (3, 4, 8)
    monkeypatch.setenv("INKLING_ATTN_FULL_SPLITS", "3")
    assert not waves.pair_widths()

    row = SimpleNamespace(_workers=lambda dev: (None, 110))
    monkeypatch.setitem(sys.modules, "wave_kernels", SimpleNamespace(attn_row=row))
    monkeypatch.setattr(waves, "__package__", "wave_kernels")
    calls = []
    kernel = SimpleNamespace(reduction_parts=lambda n: 6, splits=lambda count, limit: 1)
    kernel.attend_many = lambda *a, **kw: calls.append(kw.get("paired", False))

    def run(width):
        rows = [(SimpleNamespace(device=lambda: None),)] * width
        waves.execute(kernel, rows, 0, 1, None)
        return calls.pop()

    for n in (2, 3, 4, 8, 16, 32):
        assert waves.capture_pair(run, n) == (n in (3, 4, 8))
        assert not run(n)
    try:
        waves.capture_pair(lambda: 1 / 0)
    except ZeroDivisionError:
        pass
    assert not run(8)


def test_two_buffers_and_lower_faces(monkeypatch):
    waves = load()
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(TILE_LAYOUT="tiles",bfloat16="bf16"))

    def dst(rows, addr):
        return SimpleNamespace(shape=(1,1,rows,3072), dtype="bf16", layout="tiles",
                               memory_config=lambda: 0, buffer_address=lambda: addr)
    for left in range(1,17):
        for right in range(1,17):
            targets = [(addr, 32*i) for addr, n in [(10,left),(20,right)] for i in range(n)]
            for start in range(left+right):
                n = min(13, left+right-start)
                assert waves.destinations(dst(left,10), dst(right,20), start,n) == targets[start:start+n]
    assert waves.destinations(dst(32,10),None,15,3) == [(10,480),(10,1024),(10,1056)]


def test_group_pair_tile_boundary_with_mixed_liveness():
    waves = load()
    for count in (4, 8, 16):
        for pos in range(128):
            for size in (0, 1, 2):
                for slot in range(count):
                    lengths = [1024] * 16
                    live = [2] * 16
                    lengths[slot] = pos
                    live[slot] = size
                    # A single live token still runs the padded second row.
                    safe = not size or pos // 32 == (pos + 1) // 32
                    assert waves.group_pair_safe(lengths, live, count) == safe
        assert waves.group_pair_safe([0] * count + [31], [1] * (count + 1), count)
        assert not waves.group_pair_safe([-1] * count, [1] * count, count)


def test_group_pair_output_ranges_and_scope(monkeypatch):
    waves = load()
    workers = [110]
    row = SimpleNamespace(_workers=lambda dev: (None, workers[0]))
    monkeypatch.setitem(sys.modules, "group_pair_kernels", SimpleNamespace(attn_row=row))
    monkeypatch.setattr(waves, "__package__", "group_pair_kernels")
    calls = []
    kernel = SimpleNamespace(reduction_parts=lambda n: 6, splits=lambda count, limit: 1)

    def attend_many(data, gate, scale, **kw):
        if kw.get("paired"):
            calls.append((kw["first_row"], [x[1] for x in data]))
            assert kw["out"] is first
            assert kw["second"] is second

    kernel.attend_many = attend_many
    first, second = object(), object()

    def run(n):
        calls.clear()
        rows = [(SimpleNamespace(device=lambda: None), i) for i in range(n)]
        waves.execute(kernel, rows, 0, 1, first, second)
        return list(calls)

    for n in (2, 3, 4, 6, 8, 16, 20, 24, 28, 32):
        expected = [(i, list(range(i, min(i+16, n)))) for i in range(0, n, 16)]
        assert waves.capture_group(run, n) == (expected if n in (8, 16, 32) else [])
        assert run(n) == []
    workers[0] = 96
    assert not waves.capture_group(run, 32)
    workers[0] = 110
    kernel.reduction_parts = lambda n: 4
    assert not waves.capture_group(run, 32)
    kernel.reduction_parts = lambda n: 6
    try:
        waves.capture_group(lambda: 1 / 0)
    except ZeroDivisionError:
        pass
    assert not run(32)
