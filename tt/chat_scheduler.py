# SPDX-License-Identifier: MIT
"""Bound stalls for short requests during one long Inkling prefill.

The TT plugin still schedules each phase. We give it one short admission
opportunity between aligned chunks and a bounded decode allowance for live
chats. No request is removed from the waiting queue here. KV allocation,
speculation, cancellation and outputs stay with the original scheduler.
"""

import os

from vllm_tt_plugin.scheduler import TTScheduler


SHORT_LIMIT = 4096
LONG_MINIMUM = 65536
MAX_ADMISSION_TURNS = 8


def _positions(request):
    """Charge the full request, rounded up to whole 64-token KV pages."""
    return ((request.num_prompt_tokens + request.max_tokens + 63) // 64) * 64


class InklingChatScheduler(TTScheduler):
    """Optional schedule for the 1M pool with one large and several small inputs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._chat_steps = int(os.environ["INKLING_POOL_CHAT_STEPS"])
        self._admission_turns = 0
        self._chat_batch = 0
        policy = self._decode_interleave
        if not (1 <= self._chat_steps <= 128 and self.max_model_len == 1 << 20
                and self._prefill_chunk_alignment == self.max_num_scheduled_tokens == 8192
                and policy._enabled and policy._decode_steps == 1 and policy._prefill_steps == 1):
            raise ValueError("The chat schedule requires the interleaved 8K chunk profile with a 1M KV pool")

    def _long_partial(self):
        if (self._forced_mode.value != "default" or self.policy.value != "fcfs"
                or self.num_waiting_for_streaming_input or self.skipped_waiting
                or self.connector is not None):
            return None
        partials = [x for x in self.running if x.is_prefill_chunk]
        if len(partials) == 1 and partials[0].num_prompt_tokens >= LONG_MINIMUM:
            return partials[0]
        return None

    def _short_admissions(self):
        if (not self.waiting or len(self.running) >= self.max_num_running_reqs
                or self._admission_turns >= MAX_ADMISSION_TURNS):
            return 0
        # A partial prompt holds its slot but its future KV pages may not
        # be allocated yet. Leave space for every request through max_tokens.
        remaining = self.max_model_len - sum(map(_positions, self.running))
        step = self.max_num_scheduled_tokens
        take = 0
        for req in self.waiting:
            if (take + len(self.running) == self.max_num_running_reqs
                    or req.status.name != "WAITING" or req.num_computed_tokens
                    or req.num_prompt_tokens > min(SHORT_LIMIT, step)
                    or req.has_encoder_inputs or req.lora_request is not None
                    or _positions(req) > remaining):
                break
            take += 1
            remaining -= _positions(req)
            step -= req.num_prompt_tokens
        return take

    def _schedule_without_pending_output_resumes(self, throttle_prefills=False):
        if self._long_partial() is None:
            self._admission_turns = 0
            return super()._schedule_without_pending_output_resumes(throttle_prefills)
        self._chat_batch = self._short_admissions()
        policy = self._decode_interleave
        saved = policy._decode_steps
        try:
            # Let queued short requests join first. Once running, let chats
            # produce a useful burst before the next long chunk. Both the
            # decision and the phase accounting must see the same allowance.
            if not self._chat_batch and any(
                x.num_prompt_tokens <= SHORT_LIMIT and not x.is_prefill_chunk for x in self.running
            ):
                policy._decode_steps = self._chat_steps
            return super()._schedule_without_pending_output_resumes(throttle_prefills)
        finally:
            policy._decode_steps = saved
            self._chat_batch = 0

    def _schedule_prefill_only(self):
        if not self._chat_batch:
            self._admission_turns = 0
            return super()._schedule_prefill_only()
        # A request omitted for this one step retains its physical state
        # slot. Restrict admission to the leading short requests, leaving
        # the parent to check capacity and update the real waiting queue.
        paused = next(x for x in self.running if x.is_prefill_chunk)
        saved = self.max_num_running_reqs
        self.running = [x for x in self.running if x is not paused]
        self.max_num_running_reqs = len(self.running) + self._chat_batch
        try:
            result = super()._schedule_prefill_only()
            if result.total_num_scheduled_tokens:
                self._admission_turns += 1
            else:
                # A rejected admission must not block a live continuation.
                self._admission_turns = MAX_ADMISSION_TURNS
            return result
        finally:
            self.running.insert(0, paused)
            self.max_num_running_reqs = saved
