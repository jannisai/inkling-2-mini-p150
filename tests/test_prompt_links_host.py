# SPDX-License-Identifier: MIT
"""The two networks must deliver every unchanged argument to exactly one core."""
from collections import namedtuple
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


Coord = namedtuple("Coord", "x y")


class Reader:
    pass


class Writer:
    pass


@pytest.fixture
def workers(monkeypatch):
    api = SimpleNamespace(
        CoreCoord=Coord, CoreRange=lambda a, b: (a, b), CoreRangeSet=tuple,
        NOC=SimpleNamespace(NOC_0=0, NOC_1=1),
        DataMovementProcessor=SimpleNamespace(RISCV_1=1, RISCV_0=0),
        ReaderConfigDescriptor=Reader, WriterConfigDescriptor=Writer,
        DataMovementConfigDescriptor=SimpleNamespace, KernelDescriptor=SimpleNamespace,
    )
    monkeypatch.setitem(sys.modules, "ttnn", api)
    spec = spec_from_file_location("grid", Path(__file__).parents[1]/"tt/kernels/worker_grid.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("INKLING_PROMPT_LINKS", "1")
    return module


@pytest.mark.parametrize("mode", ["1", "2"])
def test_partitions(workers, monkeypatch, mode):
    monkeypatch.setenv("INKLING_PROMPT_LINKS", mode)
    sites = ("controller", "message", "gate", "sum", "router")
    if mode == "2":
        sites += ("score", "norm", "mix")
    for count in (2, 4, 55, 91, 96, 104, 110):
        # Exercise a non-raster input order, including a partial row.
        items = [(Coord(i % 11, i // 11), [5000+i, i, 2*i]) for i in reversed(range(count))]
        for site in sites:
            for reader, kind in enumerate((Writer, Reader)):
                pair = workers.prompt_kernels(8192, site, config=kind(), runtime_args=items,
                                               common_runtime_args=[19], defines=[("test", "1")])
                assert len(pair) == 2
                assigned = set()
                for side, spec in enumerate(pair):
                    assert spec.config.processor == reader
                    assert spec.config.noc == (side if reader else 1-side)
                    assert spec.common_runtime_args == [19] and spec.defines == [("test", "1")]
                    cells = {Coord(x, y) for a, b in spec.core_ranges
                             for x in range(a.x, b.x+1) for y in range(a.y, b.y+1)}
                    assert spec.runtime_args == [(c, args) for c, args in items if c in cells]
                    assert len(cells) == len(spec.runtime_args)
                    assert not assigned.intersection(cells)
                    assigned.update(cells)
                assert assigned == set(dict(items))
                right = site in ("controller", "score", "norm", "mix")
                assert len(pair[0].runtime_args) == (count*(67 if right else 50)+50)//100
                first = [c.x for c, _ in pair[0].runtime_args]
                last = [c.x for c, _ in pair[1].runtime_args]
                assert min(first) >= max(last) if right else max(first) <= min(last)


def test_fallbacks(workers, monkeypatch):
    items = [(Coord(0, 0), [1]), (Coord(1, 0), [2])]
    for value, size, cfg, args in [
        ("0", 8192, Reader(), items), ("1", 2048, Writer(), items),
        ("1", 4096, object(), items), ("1", 8192, Reader(), []),
        ("1", 8192, Writer(), [*items, (Coord(13, 9), [3])]),
    ]:
        monkeypatch.setenv("INKLING_PROMPT_LINKS", value)
        result, = workers.prompt_kernels(size, "sum", config=cfg, runtime_args=args)
        assert result.config is cfg and result.runtime_args is args
