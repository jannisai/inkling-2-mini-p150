# SPDX-License-Identifier: MIT
"""Regression tests for the pooled verifier's sampling source."""

from types import SimpleNamespace as NS

import pytest
import torch

from tt.mtp_sampling import final_rows


def taps(n, offset):
    values = torch.arange(offset, n + offset, dtype=torch.float)
    return [values.view(1, 1, n, 1).expand(1, 1, n, 2304).clone()]


def make(submitted):
    solo = NS(pending=2, taps=taps(8, 123))
    engine = NS(
        pending=True,
        solo=solo,
        verified_slots=0,
        live=[1, 0, 0, 0],
        batch=4,
        width=2,
        taps=taps(8, 70),
        tail=None,
    )
    return NS(engine=engine, submitted=submitted)


def test_single_never_reads_stale_packed_buffer():
    spec = make([0])

    def read(x):
        assert x is spec.engine.solo.taps[-1]
        return x

    for i in range(20):
        spec.engine.solo.taps = taps(8, 123 + i)
        result = final_rows(spec, 1, read)
        assert tuple(result.shape) == (1, 2304)
        assert torch.all(result == 123 + i)


def test_mix_after_long_proposal():
    spec = make([3, 0, 2])
    spec.engine.verified_slots = 4
    spec.engine.live = [6, 0, 1, 2]
    spec.engine.solo.pending = 6
    original = spec.engine.taps[-1].clone()
    out = final_rows(spec, 3, lambda x: x)
    assert out[:, 0].tolist() == [76, 123, 74]
    assert torch.equal(original, spec.engine.taps[-1])
    spec.engine.solo.pending = 0
    spec.engine.live[0] = 1
    assert final_rows(spec, 3, lambda x: x)[:, 0].tolist() == [76, 70, 74]


def test_stale_solo_is_ignored_when_only_other_slot_is_live():
    spec = make([2])
    spec.engine.solo.pending = 0
    spec.engine.verified_slots = 4
    spec.engine.live = [0, 0, 1, 0]
    assert final_rows(spec, 1, lambda x: x)[0, 0].item() == 74


def test_near_boundary_uses_actual_tail():
    spec = make([0])
    spec.engine.solo.pending = 0
    spec.engine.tail = [taps(1, 58), None, None, None]
    assert final_rows(spec, 1, lambda x: x)[0, 0].item() == 58


def test_never_fall_back_to_stale_activations():
    spec = make([0])
    spec.engine.solo.pending = 0
    with pytest.raises(RuntimeError, match="current"):
        final_rows(spec, 1, lambda x: x)
    spec.engine.solo.pending = 2
    spec.submitted = [3]
    spec.engine.live[3] = 1
    with pytest.raises(RuntimeError, match="physical"):
        final_rows(spec, 1, lambda x: x)
