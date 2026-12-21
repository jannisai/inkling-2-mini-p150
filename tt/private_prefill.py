# SPDX-License-Identifier: MIT
"""Replay a position-zero prefill into one private sliding ring.

The live prompt length and page map are trace inputs. Only a whole initial
chunk that fits in the ring can use this code. Larger prompts, subsequent
chunks, pooled page maps and concurrent slots use normal prefill.

A decode trace may reserve persistent storage after prompt capture. Keep all
prompt I/O alive across recapture, so invalidating the prompt trace does not
itself invalidate an otherwise healthy decode trace.
"""
import os

import ttnn

from .multi_stream import _corruptible_scope, program_count, trace_region
from .trace_guard import allocations
from .traced_prefill import TracedPrefill


def lengths(model, slots):
    if (os.getenv("INKLING_PRIVATE_PREFILL_TRACE") != "1" or slots != 1 or not model.long_context
            or model.pool_global or model.args.max_seq_len > 65536):
        return ()
    limit = min(1024, model.local_blocks * model.block_size)
    return tuple(n for n in model.args.prefill_buckets if n in (128, 512, 1024) and n <= limit)


class PrivatePrefill(TracedPrefill):
    def __init__(self, model, sizes, *, taps=False):
        super().__init__(model, False)
        if (not model.long_context or model.pool_global or not sizes or any(
                s > min(model.local_blocks*model.block_size, 1024) or s % model.block_size for s in sizes)):
            raise ValueError("Private prompt traces must fit entirely within one sliding ring")
        self.sizes = tuple(sizes)
        self.taps = taps
        self.resident = {}
        self.storage = None
        self.replays = 0
        self.deferred = False

    def _body(self, bucket):
        model = self.model
        tokens, pages = bucket.inputs[:2]
        size = tokens.shape[-1]
        if os.getenv("INKLING_BAND_PAGED_KV") == "1":
            bucket.tail.band_global_pages = pages
        taps = [] if self.taps else None
        hidden = model._body(model._embed(tokens), None, pages, size, bucket.tail, taps=taps)
        raw = (model._head(bucket.tail.collect(hidden, 1)), *(taps or []))
        if len(raw) != (5 if self.taps else 1):
            raise RuntimeError("Missing draft features from prompt capture")
        if size not in self.resident:
            self.resident[size] = raw
        else:
            for source, target in zip(raw, self.resident[size], strict=True):
                ttnn.assign(source, target)
        return self.resident[size]

    def compile(self, sizes=None):
        if not self.buckets:
            super().compile(self.sizes if sizes is None else sizes)
            # Compile the final copies before recording the first program.
            for bucket in self.buckets.values():
                self._body(bucket)
            ttnn.synchronize_device(self.device)

    def _signature(self):
        buffers = allocations(self.device, native=True)
        built = program_count(self.device)
        if buffers is None or built is None:
            return None
        return built, buffers

    def _release(self):
        ttnn.synchronize_device(self.device)
        self.ready = False
        for bucket in reversed(list(self.buckets.values())):
            if bucket.trace_id is not None:
                ttnn.release_trace(self.device, bucket.trace_id)
                bucket.trace_id = None
        self.storage = None

    def capture(self):
        if self.ready:
            return
        before = self._signature()
        if before is None:
            raise RuntimeError("Cannot monitor device allocations for prompt reuse")
        with _corruptible_scope(self.device):
            super().capture()
        self.storage = self._signature()
        if self.storage != before:
            self._release()
            raise RuntimeError("New programs or persistent buffers during prompt capture")

    def _room(self):
        free = trace_region(self.device)
        return free is not None and free[1] >= len(self.sizes) * (32 << 20)

    def warm_with_spec(self, engine):
        """Allocate the decode and draft trace outputs before recording prefill.

        Even a single new persistent allocation invalidates an older prefill
        capture. Build the three traces in dependency order at server startup.
        The dummy prompt is overwritten on the next real position-zero call.
        """
        if not self.deferred:
            return
        self.deferred = False
        if not self._room():
            return
        self.compile()
        size = min(self.sizes)
        if size + engine.width > engine.draft.capacity:
            return
        prepared = self._body(self.buckets[size])
        engine.prefill(None, None, size, prepared=prepared)
        engine.prepare(0)
        engine.draft.reset()
        if self._room():
            self.capture()
            print(f"[inkling] private prompt and MTP traces ready, width {engine.width}", flush=True)

    def maybe_run(self, tokens, pages, n):
        if self.deferred or tokens.numel() not in self.sizes or not 3 <= n <= tokens.numel():
            return None
        live = self._signature()
        if self.ready and self.storage != live:
            self._release()
        if live is None:
            return None
        if not self.ready:
            if not self._room():
                return None
            self.compile()
            self.capture()
        result = self.run(tokens, pages, n, self.model)
        # Like a normal position-zero prefill this is always a short request.
        self.model._wide_global_handoff = False
        self.model._far_mask_handoff = False
        self.replays += 1
        if self.replays <= 3:
            print(f"[inkling] private prefill replay {n}/{tokens.numel()} taps={self.taps}", flush=True)
        return result

    def close(self):
        super().close()
        self.storage = None
        self.resident.clear()
