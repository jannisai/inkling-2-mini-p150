# SPDX-License-Identifier: MIT
"""Exercise real TT scheduling phases and queues. No checkpoint or card."""
from types import SimpleNamespace

import pytest

phase = pytest.importorskip("vllm_tt_plugin.scheduler")
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.request import RequestStatus

from tt.chat_scheduler import InklingChatScheduler, MAX_ADMISSION_TURNS


def req(name, n=2688, out=512, progress=0):
    return SimpleNamespace(
        request_id=name, num_prompt_tokens=n, max_tokens=out, num_computed_tokens=progress,
        is_prefill_chunk=0 < progress < n, status=RequestStatus.RUNNING if progress else RequestStatus.WAITING,
        has_encoder_inputs=False, lora_request=None,
    )


def book(n=1_000_064):
    return req("book", n, progress=8192)


def active(name="active", n=2688):
    return req(name, n, progress=n)


@pytest.fixture
def make(monkeypatch):
    # Keep the actual plugin's phase selector, bookkeeping, and queues.
    # Stand in for model construction and physical block allocation only.
    def setup(self):
        self._forced_mode = phase.TTSchedulingMode.DEFAULT
        self.policy = SchedulingPolicy.FCFS
        self.waiting = create_request_queue(self.policy)
        self.skipped_waiting = create_request_queue(self.policy)
        self.running = []
        self.max_num_running_reqs = 16
        self.max_num_scheduled_tokens = self._prefill_chunk_alignment = 8192
        self.max_model_len = 1 << 20
        self.num_waiting_for_streaming_input = 0
        self._decode_interleave = phase.TTDecodeInterleavePolicy(None)
        self.connector = None
        self.observed = []

    def step(self, *args, **kwargs):
        now = list(self.running)
        waiting = list(self.waiting)
        self.observed.append(([q.request_id for q in now], self.max_num_running_reqs,
                              [q.request_id for q in waiting]))
        result = SchedulerOutput.make_empty()
        if getattr(self,"fail", False):
            raise RuntimeError("allocation")
        if getattr(self,"reject", False):
            return result
        if not now:
            while self.waiting and len(self.running) < self.max_num_running_reqs:
                q = self.waiting.pop_request()
                q.status = RequestStatus.RUNNING
                self.running.append(q)
        for q in self.running:
            take = min(8192, q.num_prompt_tokens-q.num_computed_tokens) if q.is_prefill_chunk else 1
            q.num_computed_tokens += take
            q.is_prefill_chunk = q.is_prefill_chunk and q.num_computed_tokens < q.num_prompt_tokens
            result.num_scheduled_tokens[q.request_id] = take
            result.total_num_scheduled_tokens += take
        return result

    monkeypatch.setattr(phase, "get_tt_decode_interleave_config", lambda c: (True, 1, 1))
    monkeypatch.setattr(phase.TTScheduler, "__init__", setup)
    monkeypatch.setattr(AsyncScheduler, "schedule", step)

    def start(live=(), pending=(), steps=3):
        monkeypatch.setenv("INKLING_POOL_CHAT_STEPS", str(steps))
        s = InklingChatScheduler()
        s.running.extend(live)
        for r in pending:
            s.waiting.add_request(r)
        return s

    return start


def issued(s):
    out = s.schedule()
    assert s.max_num_running_reqs == 16
    assert s._decode_interleave._decode_steps == 1
    assert s._chat_batch == 0
    return set(out.num_scheduled_tokens)


def test_arrivals_use_free_slots_and_do_not_restart_book(make):
    long = book()
    waiting = [req(str(i)) for i in range(15)]
    s = make([long], waiting)
    for i in range(0, 15, 3):
        if i:
            assert issued(s) == {str(j) for j in range(i)}
        assert issued(s) == {str(j) for j in range(i, i+3)}
        assert s.observed[-1][1] == 3
        assert s.running[0] is long and len(s.running) == 1+i+3
        assert long.num_computed_tokens == 8192
    for _ in range(3):
        assert issued(s) == {str(j) for j in range(15)}
    assert issued(s) == {"book"}
    assert long.num_computed_tokens == 16384
    assert not s.waiting


@pytest.mark.parametrize("quota", [1, 3, 64, 128])
def test_one_turn_is_bounded_even_for_a_long_reply(make, quota):
    s = make([book(), active()], steps=quota)
    for _ in range(2):
        assert issued(s) == {"book"}
        for _ in range(quota):
            assert issued(s) == {"active"}


def test_normal_order_without_a_mixed_workload(make):
    s = make([book()])
    assert [issued(s) for _ in range(4)] == [{"book"}] * 4
    s.running.append(active(n=65536))
    assert [issued(s) for _ in range(3)] == [{"active"}, {"book"}, {"active"}]
    s = make([book(65535), active()])
    assert [issued(s) for _ in range(3)] == [{"book"}, {"active"}, {"book"}]


def test_short_batch_cannot_overtake_a_waiting_large_request(make):
    s = make([book()], [req("x"), req("other", n=9216), req("y")])
    assert issued(s) == {"x"}
    assert [r.request_id for r in s.waiting] == ["other","y"]
    assert s._short_admissions() == 0


def test_exact_budget_and_rounded_page_overflow(make):
    s = make([book()] + [active(str(i)) for i in range(14)], [req("x"),req("y")])
    assert s._short_admissions() == 1
    s.waiting.peek_request().max_tokens += 1
    assert s._short_admissions() == 0
    assert issued(s) == {"book"}
    s.running.append(active("last"))
    assert s._short_admissions() == 0


def test_busy_queue_gets_at_most_eight_consecutive_admissions(make):
    s = make([book(262144)])
    for i in range(MAX_ADMISSION_TURNS):
        s.waiting.add_request(req(str(i)))
        assert issued(s) == {str(i)}
        s.running = [x for x in s.running if x.is_prefill_chunk]
    s.waiting.add_request(req("last"))
    assert issued(s) == {"book"}
    assert issued(s) == {"last"}


@pytest.mark.parametrize("kind", ["forced", "stream", "adapter", "encoder", "resume", "blocked",
                                  "connector", "second-partial", "priority"])
def test_decline_special_cases(make, kind):
    item = req("x")
    s = make([book()], [item])
    if kind == "forced":
        s._forced_mode = phase.TTSchedulingMode.PREFILL_ONLY
    if kind == "stream":
        s.num_waiting_for_streaming_input = 1
    if kind == "adapter":
        item.lora_request = object()
    if kind == "encoder":
        item.has_encoder_inputs = True
    if kind == "resume":
        item.status = RequestStatus.PREEMPTED
    if kind == "blocked":
        s.skipped_waiting.add_request(req("skip"))
    if kind == "connector":
        s.connector = object()
    if kind == "second-partial":
        s.running.append(req("other", n=65536, progress=8192))
    if kind == "priority":
        s.policy = SchedulingPolicy.PRIORITY
    assert s._long_partial() is None or s._short_admissions() == 0


def test_rejected_admission_gives_continuation_a_turn(make):
    s = make([book()], [req("x")])
    s.reject = True
    assert not issued(s)
    s.reject = False
    assert issued(s) == {"book"}
    assert issued(s) == {"x"}


def test_exception_restores_slot_and_interleave_limits(make):
    s = make([book(), active()], [req("x")])
    s.fail = True
    with pytest.raises(RuntimeError, match="allocation"):
        s.schedule()
    assert [q.request_id for q in s.running] == ["book","active"]
    assert s.max_num_running_reqs == 16 and s._chat_batch == 0
    assert s._decode_interleave._decode_steps == 1
    s.waiting.pop_request()
    with pytest.raises(RuntimeError, match="allocation"):
        s.schedule()
    assert s.max_num_running_reqs == 16 and s._decode_interleave._decode_steps == 1


@pytest.mark.parametrize("bad", [0, -1, 129])
def test_step_bounds(bad, make):
    with pytest.raises(ValueError):
        make(steps=bad)
