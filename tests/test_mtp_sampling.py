# SPDX-License-Identifier: MIT
"""Sample the target anchor exactly once per undrafted request."""

from types import SimpleNamespace as NS
import torch
import pytest

from tt import mtp_sampling as host


def rows(n):
    return torch.arange(n).view(-1, 1).expand(-1, 2304).clone()


def test_slot_remap_and_short_tail():
    engine = NS(pending=True, batch=4, width=2, live=[2, 0, 1, 1], taps=[rows(8)], tail=None)
    spec = NS(engine=engine, submitted=[2, 3, 0, 1])
    assert host.final_rows(spec, 3, lambda x: x)[:, 0].tolist() == [4, 6, 0]
    engine.tail = [[rows(2) + 100], None, [rows(1) + 90], [rows(1) + 80]]
    assert host.final_rows(spec, 3, lambda x: x)[:, 0].tolist() == [90, 80, 100]
    with pytest.raises(RuntimeError):
        host.final_rows(spec, 4, lambda x: x)
    spec.submitted = [2, 2]
    with pytest.raises(RuntimeError):
        host.final_rows(spec, 2, lambda x: x)


def test_single_paths():
    engine = NS(pending=1, taps=[rows(4)])
    spec = NS(engine=engine)
    assert host.final_rows(spec, 1, lambda x: x)[0, 0] == 0
    engine.tail_taps = [rows(1) + 19]
    assert host.final_rows(spec, 1, lambda x: x)[0, 0] == 19
    spec = NS(pending=NS(taps=[rows(2) + 8]))
    assert host.final_rows(spec, 1, lambda x: x)[0, 0] == 8


def fixture():
    class Runner:
        def __init__(self):
            self.model = NS(_spec=True, inkling_anchor_logits=rows)
            self.random = {"s"}
            self.calls = 0

        def _request_is_speculable(self, req_id):
            return req_id not in self.random

        def _note_unspeculable_verify_rows(self, row_req_ids):
            return "unhandled"

        def walk_spec_acceptance(self, model_input, argmax_ids):
            return argmax_ids, model_input.num_valid_drafts + 1

        def _get_output_tokens(self, **kwargs):
            self.calls += 1
            assert kwargs["batch_size_per_dp"] == [3]
            assert kwargs["tt_out"][:, 0].tolist() == [0, 1, 2]
            assert kwargs["is_decode"] and not kwargs["perform_device_sampling"]
            assert kwargs["sampling_params"] == "current"
            return [torch.tensor([[33], [34], [35]])], [None]

    assert host.install(Runner) and not host.install(Runner)
    r = Runner()
    step = NS(
        row_req_ids=["g", "s", "c"], num_valid_drafts=torch.tensor([1, 0, 0, 0]), tt_sampling_params="current"
    )
    ids = torch.tensor([[51, 52], [20, -1], [31, -1], [99, -1]], dtype=torch.int32)
    return r, step, ids


def test_greedy_mixed_with_two_host_requests():
    runner, step, ids = fixture()
    runner.random.add("c")
    assert not runner._request_is_speculable("c")
    runner._note_unspeculable_verify_rows(step.row_req_ids)
    out, n = runner.walk_spec_acceptance(step, ids)
    assert n.tolist() == [2, 1, 1, 1]
    assert out.tolist() == [[51, 52], [34, -1], [35, -1], [99, -1]]
    assert ids[1, 0] == 20 and runner.calls == 1


def test_greedy_and_foreign_models_unchanged():
    r, step, ids = fixture()
    r.random.clear()
    assert r.walk_spec_acceptance(step, ids)[0] is ids and not r.calls
    r.model = NS()
    r.random.add("g")
    assert r._note_unspeculable_verify_rows(step.row_req_ids) == "unhandled"
    assert r.walk_spec_acceptance(step, ids)[0] is ids and not r.calls


def test_refuse_real_draft_in_sampled_row():
    r, step, ids = fixture()
    r.random.add("g")
    with pytest.raises(RuntimeError, match="proposal"):
        r.walk_spec_acceptance(step, ids)
    assert not r.calls


def test_only_replace_requested_outputs():
    runner, step, ids = fixture()
    out, _ = runner.walk_spec_acceptance(step, ids)
    assert out[:, 0].tolist() == [51, 34, 31, 99]
    assert runner.calls == 1
