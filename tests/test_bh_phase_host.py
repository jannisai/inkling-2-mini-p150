# SPDX-License-Identifier: MIT
"""Only known Blackhole code and BFP4 HiFi3 kernels can select the phase pair."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from tt.kernels import bh_phase, dense_stream


def test_rejects_unknown_matmul():
    with pytest.raises(ValueError, match="Unexpected Blackhole"):
        bh_phase.transform(b"unrecognized")


def test_pinned_header_scope():
    root = os.getenv("TT_METAL_HOME")
    if not root or not (Path(root) / bh_phase.LIB).is_file():
        pytest.skip("Needs the Blackhole SDK for the image build")
    header = (Path(root) / bh_phase.LIB).read_bytes()
    if b"INKLING_BH_PHASE02_AVAILABLE" in header:
        changes = header.decode()
    else:
        changes = bh_phase.transform(header)
    assert changes.count("#ifdef INKLING_BH_PHASE02\n") == 4
    assert changes.count("#define INKLING_BH_PHASE02_AVAILABLE 1") == 1
    assert changes.count("MathFidelity::HiFi3 ? 2u : ") == 3
    assert changes.count("MathFidelity::HiFi3 ? 2 : ") == 1
    assert changes.count(bh_phase.INCREMENT) == 1
    # Compiling without the new define still exposes all stock phase loops.
    plain = []
    skipping = False
    for line in changes.splitlines(keepends=True):
        if line.strip() == "#ifdef INKLING_BH_PHASE02":
            skipping = True
        elif skipping and line.strip() == "#else":
            skipping = False
        elif not skipping:
            plain.append(line)
    assert "".join(plain).count(bh_phase.COUNT) == 3


@pytest.mark.parametrize("enabled", ("0", "1"))
@pytest.mark.parametrize("weight", ("bf16", "bfp4", "bfp8"))
@pytest.mark.parametrize("precision", (0, 2, 3, 4))
def test_switch_only_applies_to_the_empty_phase(monkeypatch, enabled, weight, precision):
    monkeypatch.setitem(
        sys.modules, "ttnn", SimpleNamespace(bfloat4_b="bfp4", MathFidelity=SimpleNamespace(HiFi3=3))
    )
    monkeypatch.setenv("INKLING_BFP4_PHASE02", enabled)
    on = enabled == "1" and weight == "bfp4" and precision == 3
    assert dense_stream.phase_defines(weight, precision) == ([("INKLING_BH_PHASE02", "1")] if on else [])
