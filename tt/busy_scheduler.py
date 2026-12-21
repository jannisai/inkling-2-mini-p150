# SPDX-License-Identifier: MIT
"""Let an already generating chat advance between 4K prompt chunks.

The scheduler alone controls the token budget. Both the runner and the draft
still handle a full 8K prompt when no decode is active. Existing TT code keeps
ownership of KV blocks, preemption, fairness and the choice of the next phase.
"""
import os

from vllm_tt_plugin.scheduler import TTScheduler

from .prefill_buckets import scheduler_alignment


class InklingScheduler(TTScheduler):
    def _schedule_prefill_only(self):
        busy = int(os.getenv("INKLING_BUSY_PREFILL_ROWS", "0"))
        if not busy or not any(not req.is_prefill_chunk for req in self.running):
            return super()._schedule_prefill_only()
        previous = self.max_num_scheduled_tokens
        alignment = self._prefill_chunk_alignment
        limit = scheduler_alignment(alignment, busy)
        if previous < limit:
            raise ValueError("Busy prefill cannot increase the TT scheduler budget")
        # The base scheduler temporarily hides the running decoders inside
        # this call. Inspect them on entry and restore both fields on exit.
        self.max_num_scheduled_tokens = limit
        self._prefill_chunk_alignment = limit
        try:
            return super()._schedule_prefill_only()
        finally:
            self.max_num_scheduled_tokens = previous
            self._prefill_chunk_alignment = alignment
