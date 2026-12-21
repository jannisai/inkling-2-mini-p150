# SPDX-License-Identifier: MIT
"""Validate the measured SRAM geometries without importing ttnn."""
from pathlib import Path
import runpy

options = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tt/experts/row_storage.py"))
layout = options["expert_layout"]


def configure(env):
    for name, value in (("PREFILL_EXPERT_L1", "1"), ("GATE_BANKS", "auto"), ("GATE_STRIP", "24"),
                        ("GATE_PAIR", "0"), ("GATE_EARLY", "long"), ("EXPERT_PREFETCH", "auto"),
                        ("EXPERT_PROBE", "0")):
        env.setenv("INKLING_"+name, value)


def test_layout_and_row_addresses(monkeypatch):
    configure(monkeypatch)
    for n in (128, 512, 1024, 2048, 4096, 8192):
        # Mimic the padding in routed_prefill.make_plan, including the
        # second 128-entry label page on a 128-token prompt.
        blocks = (n * 8 + 128 * 31) // 32
        groups = (blocks + 127) // 128 * 128
        args = (2304, 32, (11, 10), 8, True, False)
        result = layout(n, groups, *args)
        assert result == (24 if n <= 1024 else 12, {4096: 2, 8192: 4}.get(n, 0))
        assert layout(n, groups+128, *args) is None
        _, spacing = result
        if spacing:
            rows = range(groups*32)
            local = [i//spacing for i in rows if not i%spacing]
            remote = [i-i//spacing-1 for i in rows if i%spacing]
            assert local == list(range(-(-len(rows)//spacing)))
            assert remote == list(range(len(rows)-len(local)))


def test_other_profiles_keep_their_buffers(monkeypatch):
    configure(monkeypatch)
    args = [8192, 2176, 2304, 32, (11, 10), 8, True, False]
    for i, bad in enumerate((3072, 2208, 4096, 64, (14, 10), 4, False, True)):
        assert layout(*args[:i], bad, *args[i+1:]) is None
    for name, value in (("PREFILL_EXPERT_L1", "0"), ("GATE_BANKS", "0"), ("GATE_STRIP", "12"),
                        ("GATE_PAIR", "1"), ("GATE_EARLY", "0"), ("EXPERT_PREFETCH", "all"),
                        ("EXPERT_PROBE", "1")):
        with monkeypatch.context() as env:
            env.setenv("INKLING_"+name, value)
            assert layout(*args) is None
