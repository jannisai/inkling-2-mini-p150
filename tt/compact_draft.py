# SPDX-License-Identifier: MIT
"""Fixed-shape DSpark proposal and verification on the private sliding-ring model.

Two traces share persistent target features. A verification snapshots the recurrent
state and emits all greedy decisions. Before the next proposal, only the retained
input prefix advances the recurrent state and the drafter's context.
"""
from contextlib import contextmanager
import os
import time

import torch
import ttnn

from .draft import Draft
from .kernels import draft_cache
from .multi_stream import _corruptible_scope, copy_host_to_device, live_buffers, program_count
from .verify import Verifier


def _zeros(device, rows, width, dtype, heads=1):
    return ttnn.zeros((1, heads, rows, width), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


class ResidentDraft(Draft):
    """The published draft's weights, with storage for one bounded context."""

    def __init__(self, target, root, proposals, *, tail=0):
        from .kernels.offer_width import history_width
        self.tail_size = tail
        self.capacity = int(target.args.max_seq_len)
        limit = history_width() - 1
        window_angles = (os.getenv("INKLING_PRIVATE_LONG_DRAFT") == "1"
                         and not getattr(target, "pool_global", False)
                         and os.getenv("INKLING_DRAFT_PACKED") == "1" and self.capacity > 4096)
        large_pool = (getattr(target, "pool_global", False) and os.getenv("INKLING_POOL_LONG_DRAFT") == "1"
                      and os.getenv("INKLING_DRAFT_PACKED") == "1" and self.capacity > 4096)
        max_context = (1048576 if window_angles or large_pool else
                       262144 if getattr(target, "pool_global", False) else 4096)
        window_angles |= large_pool
        if not 1 <= proposals <= limit or self.capacity % 32 or not 32 <= self.capacity <= max_context:
            raise ValueError(f"Expected 1 to {limit} proposals and a multiple of 32 up to {max_context} positions")
        self.proposals = proposals
        self.draft_vocab = int(os.getenv("INKLING_DRAFT_VOCAB", "0"))
        self.ranking = os.getenv("INKLING_DRAFT_RANKING")
        if self.draft_vocab < 0 or self.draft_vocab % 32:
            raise ValueError("Draft vocabulary limit must be zero or whole tiles")
        self.weight_dtype = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b}[
            os.getenv("INKLING_DRAFT_MATRIX_FORMAT", "bf16")]
        super().__init__(target, root)
        if os.getenv("INKLING_DRAFT_HIFI2") == "1":
            self.ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2,
                         math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
        # Large contexts use PackedDraft exclusively. Its own rolling cache replaces
        # the single-request scratch allocation. Rotary positions remain absolute.
        self.meta = draft_cache.Metadata(self.device, self.capacity, proposals + 1, self.cfg,
                                         **({"window_angles": True} if window_angles else {}))
        self.last = _zeros(self.device, 1, 2304, ttnn.bfloat16)
        self.kv = [tuple(_zeros(self.device, self.capacity, 128, ttnn.bfloat16, 8) for _ in range(2))
                   for _ in range(3)] if self.capacity <= 4096 else []

    def reset(self):
        # Old pages fall outside the new mask. The next prompt always supplies a new anchor.
        self.length = 0

    def _matrix(self, w):
        return self._upload(w.T[None, None], self.weight_dtype)

    def _choose(self, score):
        # Choose on the softcapped FP32 row. Rounding this to BF16 can create
        # additional ties. Only target-verified tokens ever reach the output.
        from .kernels.logit_softcap import greedy_rows
        return greedy_rows(score, self.cap, token_map=self.token_map)[:, :1]

    def _append_fixed(self, taps, angles):
        rounded = [ttnn.typecast(ttnn.typecast(x, ttnn.bfloat16), ttnn.float32) for x in taps]
        kv = self._project_context(rounded, angles)
        anchors = self._mix(rounded, 3, self.anchor_norm)
        draft_cache.store(kv, anchors, self.kv, self.last, self.meta.control)

    def prefill(self, taps, count, start):
        if len(taps) != 4 or not 1 <= count <= taps[0].shape[2] or start != self.length:
            raise ValueError("The draft needs four target features in prompt order")
        self.meta.submit(start, count, 0, prefill=True)
        self._append_fixed(taps, self._angles(start, taps[0].shape[2]))
        self.length += count

    def step(self, taps):
        self.meta.prepare()
        self._append_fixed(taps, self.meta.context)
        return self._run_proposal(self.meta.anchor, self.proposals, 0, self.meta.masks, self.meta.query)


class CompactMTP:
    """One request at a time. observe() scores a block, advance() commits its accepted input prefix."""

    def __init__(self, model, root, proposals=1, traced=True):
        if not model.long_context or model.pool_global:
            raise ValueError("Compact verification needs the private ring and global page table")
        self.device = model.mesh_device
        self.model = model
        tail = int(os.getenv("INKLING_DRAFT_PROMPT_TAIL", "0"))
        if tail and os.getenv("INKLING_DRAFT_PACKED") != "1":
            raise ValueError("Prompt-specific proposals require a single packed draft")
        self.draft = ResidentDraft(model, root, proposals, tail=tail) if tail else ResidentDraft(model, root, proposals)
        if os.getenv("INKLING_DRAFT_PACKED") == "1":
            from .batched_draft import PackedOne
            self.draft = PackedOne(self.draft)
        self.width = proposals + 1
        self.match = int(os.getenv("INKLING_DRAFT_MATCH", "0"))
        if self.match and not 4 <= self.match <= 64:
            raise ValueError("INKLING_DRAFT_MATCH takes zero or 4 to 64")
        self.only_context = (self.match and os.getenv("INKLING_DRAFT_MATCH_APPEND") == "1"
                             and os.getenv("INKLING_DRAFT_PACKED") == "1")
        self.lookup = None
        self.evaluating_ids = ()
        threshold = float(os.getenv("INKLING_MTP_MIN_MARGIN", "0"))
        if threshold < 0 or not threshold < float("inf"):
            raise ValueError("INKLING_MTP_MIN_MARGIN must be finite and nonnegative")
        self.gate = threshold if self.width >= 3 else 0.0
        if self.gate and self.width >= 4:
            self.third_gate = float(os.getenv("INKLING_MTP_THIRD_MARGIN", "1"))
            if not self.gate <= self.third_gate < float("inf"):
                raise ValueError("Third proposal threshold must be finite and >= second proposal threshold")
        if self.gate and not getattr(self.draft, "record_margin", False):
            raise ValueError("Variable depth requires a packed single-slot draft with score margins")
        if self.width > 4 and os.getenv("INKLING_DRAFT_PREDICTIONS") != "1":
            raise ValueError("Long offers need direct prediction rows")
        # Keep the neural head at its calibrated depth when the additional
        # target rows are reserved for exact prefix matches.  Build the meta
        # buffer at the full width because the verifier can commit all rows.
        self.neural = int(os.getenv("INKLING_DRAFT_NEURAL_LIMIT", "0"))
        if self.neural:
            if not (self.gate and 2 <= self.neural <= proposals and self.match
                    and os.getenv("INKLING_DRAFT_PACKED") == "1"):
                raise ValueError("An adaptive packed lookup needs 2..K neural predictions")
            self.draft.proposals = self.neural
        self.verifier = Verifier(model)
        if self.width >= 4 and not (self.verifier.history.compact and getattr(self.draft, "flat", False)
                and self.draft.last_only and self.draft.batch == 1 and all(os.getenv(name) == "1" for name in (
                    "INKLING_GROUP_GLOBAL_KV", "INKLING_VERIFY_HEAD_CHAIN", "INKLING_SLIDING_HEADS",
                    "INKLING_HEADROWS_CACHE_WRITE", "INKLING_ROW_TAIL", "INKLING_ATTN_ROW"))):
            raise ValueError("Four-row verification needs the compact single-client profile")
        self.traced = traced
        self.traces = {}
        self.pending = self.evaluated = 0
        self.inputs = []
        self.taps = [_zeros(self.device, self.width, 2304, ttnn.float32) for _ in range(4)]
        for i in range(self.width):
            self.inputs.append(copy_host_to_device(self._inputs(i, 0), mesh_device=self.device))

        from .kernels.verify_inputs import PackedVerifierInputs
        self.packed_inputs = PackedVerifierInputs.for_model(model, self.inputs)
        if self.gate:
            self.pair_inputs = PackedVerifierInputs.for_model(model, self.inputs[:2])
            self.pad_feature = _zeros(self.device, self.width-2, 2304, ttnn.float32)
            if self.width >= 4:
                self.triple_inputs = PackedVerifierInputs.for_model(model, self.inputs[:3])
                self.triple_pad = _zeros(self.device, self.width-3, 2304, ttnn.float32)
            self.deeper = {
                n: (PackedVerifierInputs.for_model(model, self.inputs[:n]),
                    _zeros(self.device, self.width-n, 2304, ttnn.float32))
                for n in range(4, self.width)
            }

    def _inputs(self, position, token):
        return self.model.prepare_decode_inputs_host(torch.tensor([[token]]), torch.tensor([position]))

    def _set_inputs(self, start, ids):
        # Short prompts, unpadded tails and the one-row audit use the
        # original inputs directly without going through _verify.
        if self.packed_inputs is not None and len(ids) == self.width:
            self.packed_inputs.submit([(token,start+i) for i,token in enumerate(ids)])
            return
        for i, token in enumerate(ids):
            copy_host_to_device(self._inputs(start + i, token), self.inputs[i])

    @property
    def length(self):
        return self.draft.length

    @contextmanager
    def prefill_guard(self):
        """Scope a complete scheduler prefill, including all of its device temporaries.

        Verification writes transient scratch at addresses baked into its trace.
        Queue-ordered temporary allocations are fine. A new persistent page at
        one of those addresses would be overwritten on replay.
        """
        self._holding = False
        if self.traces and os.getenv("INKLING_MTP_REUSE") == "1":
            native = os.getenv("INKLING_NATIVE_GUARD") == "1"
            if native:
                from .trace_guard import allocations
                snapshot = lambda: (program_count(self.device), allocations(self.device, native=True))
            else:
                snapshot = lambda: live_buffers(self.device)
            before = snapshot()
            if native and None in before:
                before = None
            self._holding = before is not None
        if not self._holding:
            self.close()
            yield
            return
        ok = False
        try:
            with _corruptible_scope(self.device):
                yield
            after = snapshot()
            ok = after is not None and after == before
            if native and not ok and after is not None:
                print(f"[mtp] prefill programs {before[0]} -> {after[0]}, "
                      f"persistent allocations changed={before[1] != after[1]}", flush=True)
        finally:
            self._holding = False
            if not ok:
                print("[mtp] releasing traces after prefill changed the live device buffers", flush=True)
                self.close()
            else:
                print("[mtp] retained traces across prefill with unchanged device buffers", flush=True)

    def close(self):
        if self.traces:
            ttnn.synchronize_device(self.device)
            for tid, _ in self.traces.values():
                ttnn.release_trace(self.device, tid)
            self.traces.clear()

    def prefill(self, tokens, pages, count, start=0, capture=None, *, prepared=None, image=None):
        if start == 0:
            if not getattr(self, "_holding", False):
                self.close()
            self.pending = self.evaluated = 0
            self.tail_taps = None
            self.draft.reset()
            if getattr(self, "match", 0):
                from .verified_suffix import SuffixIndex
                self.lookup = SuffixIndex(self.match)
                self.evaluating_ids = ()
        if self.pending or self.length != start or start + count > self.draft.capacity:
            raise ValueError("Invalid compact draft prefill")
        if prepared is None:
            taps = []
            logits = self.model.prefill(tokens, pages, n_real=count, start=start, capture=capture, taps=taps,
                                        **({"image": image} if image is not None else {}))
        else:
            if capture is not None or len(prepared) != 5 or (start and any(
                    x.shape[-2] != count for x in prepared[1:])):
                raise ValueError("Continuation taps must cover one complete prompt chunk")
            logits, *taps = prepared
        if getattr(self.draft, "prompt_tail", None) is not None:
            self.draft.prompt_tail.append(tokens, count, start)
        if getattr(self, "lookup", None) is not None and tokens is not None:
            prompt = getattr(self.draft, "prompt_tail", None)
            if prompt is not None:
                self.lookup.extend(prompt.prompt[start:start+count])
            else:
                ids = tokens if isinstance(tokens, torch.Tensor) else ttnn.to_torch(tokens)
                self.lookup.extend(ids.reshape(-1)[:count].tolist())
        self.draft.prefill(taps, count, start)
        return logits

    def _verify(self):
        if self.packed_inputs is not None:
            self.packed_inputs.expand()
        chosen, taps = self.verifier.evaluate(self.inputs, greedy=True)
        if len(taps) != 4:
            raise ValueError("Expected all four target taps")
        for src, dst in zip(taps, self.taps):
            ttnn.assign(src, dst)
        return chosen

    def _set_pair_inputs(self, start, ids):
        if self.pair_inputs is not None:
            self.pair_inputs.submit([(token, start+i) for i, token in enumerate(ids)])
        else:
            self._set_inputs(start, ids)

    def _set_triple_inputs(self, start, ids):
        if self.triple_inputs is not None:
            self.triple_inputs.submit([(token, start+i) for i, token in enumerate(ids)])
        else:
            self._set_inputs(start, ids)

    def _set_deeper_inputs(self, start, ids):
        packed, _ = self.deeper[len(ids)]
        if packed is not None:
            packed.submit([(token, start+i) for i, token in enumerate(ids)])
        else:
            self._set_inputs(start, ids)

    def _verify_pair(self):
        return self._verify_short(2, self.pair_inputs, self.pad_feature)

    def _verify_triple(self):
        return self._verify_short(3, self.triple_inputs, self.triple_pad)

    def _verify_short(self, count, packed, padding):
        if packed is not None:
            packed.expand()
        chosen, taps = self.verifier.evaluate(self.inputs[:count], greedy=True)
        # Only the leading count rows can commit. Keep fixed input addresses for all draft traces.
        for src, dst in zip(taps, self.taps, strict=True):
            ttnn.assign(ttnn.concat([src, padding], dim=2), dst)
        return chosen

    def _draft(self):
        return self.draft.step(self.taps)

    def _append_only(self):
        # Context and anchor outputs are the only recurrent draft state.
        # The subsequent masked prediction block is private to each step.
        d = self.draft
        d.meta.prepare()
        d._append(self.taps, d.meta.context, d.meta.control)

    def _draft_prefix(self):
        return self.draft.step(self.taps, prefix=True)

    def _prepare_prefix(self, anchor, *, capture):
        # Both draft masks share the device control word. Record the
        # narrow layout with zero live rows even on a long first prompt.
        # The scratch proposal never writes an accepted history row.
        if getattr(self.draft, "prefix_limit", 0):
            self.draft.meta.submit(0, 0, anchor)
            if capture:
                self._capture("draft_prefix", self._draft_prefix)
            else:
                self._draft_prefix()
            self.draft.meta.submit(self.length, 0, anchor)

    def _capture(self, name, function):
        built = program_count(self.device)
        with _corruptible_scope(self.device):
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            out = function()
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
        if built is not None and program_count(self.device) != built:
            ttnn.release_trace(self.device, tid)
            raise RuntimeError(f"New programs appeared while recording the {name} trace")
        self.traces[name] = (tid, out)

    def prepare(self, anchor):
        """Build every program, then capture. The first proposal has zero new target features."""
        if self.pending or self.length < 1 or self.length + self.width > self.draft.capacity:
            raise ValueError("Cannot capture this verification width at the current position")
        if not self.traced or self.traces:
            return
        started = time.perf_counter()
        self._set_inputs(self.length, [anchor] * self.width)
        self.draft.meta.submit(self.length, 0, anchor)
        # The scratch step touches only future KV positions. Restore all convolution
        # histories before accepting a real token, including after the capture.
        if self.gate:
            self._set_pair_inputs(self.length, [anchor, anchor])
            self._verify_pair()
            self.verifier.commit(2, 1)
            self.verifier.commit(2, 0)
            if self.width >= 4:
                self._set_triple_inputs(self.length, [anchor] * 3)
                self._verify_triple()
                for keep in (1,2):
                    self.verifier.commit(3, keep)
                self.verifier.commit(3, 0)
            for n, tensors in self.deeper.items():
                self._set_deeper_inputs(self.length, [anchor]*n)
                self._verify_short(n, *tensors)
                for keep in range(1, n):
                    self.verifier.commit(n, keep)
                self.verifier.commit(n, 0)
            self._set_inputs(self.length, [anchor] * self.width)
        self._verify()
        for keep in range(1, self.width):
            self.verifier.commit(self.width, keep)
        self.verifier.commit(self.width, 0)
        self._draft()
        if getattr(self, "only_context", False):
            self._append_only()
        self._prepare_prefix(anchor, capture=False)
        ttnn.synchronize_device(self.device)
        if self.gate:
            self._capture("pair", self._verify_pair)
            self._capture(("pair_commit", 1), lambda: self.verifier.commit(2, 1))
            self.verifier.commit(2, 0)
            if self.width >= 4:
                self._capture("triple", self._verify_triple)
                for keep in (1, 2):
                    self._capture(("triple_commit", keep), lambda k=keep: self.verifier.commit(3, k))
                self.verifier.commit(3, 0)
            for n in self.deeper:
                self._capture(f"n{n}", lambda n=n: self._verify_short(n, *self.deeper[n]))
                for keep in range(1, n):
                    self._capture((f"n{n}_commit", keep), lambda n=n, k=keep: self.verifier.commit(n, k))
                self.verifier.commit(n, 0)
        self._capture("verify", self._verify)
        self._capture("draft", self._draft)
        if getattr(self, "only_context", False):
            self._capture("append", self._append_only)
        self._prepare_prefix(anchor, capture=True)
        if (os.getenv("INKLING_MTP_COMMIT_TRACE") == "1" and self.verifier.history.compact
                and self.width > 1):
            for keep in (range(1, self.width) if (self.gate or self.width >= 4) else (self.width-1,)):
                self._capture(("commit", keep), lambda keep=keep: self.verifier.commit(self.width, keep))
        self.verifier.commit(self.width, 0)
        ttnn.synchronize_device(self.device)
        print(f"[mtp] captured width {self.width} in {time.perf_counter()-started:.2f}s", flush=True)

    def _run(self, name, fn):
        if not self.traced:
            return fn()
        tid, result = self.traces[name]
        ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
        return result

    def observe(self, start, ids):
        """Verify exactly the submitted inputs. Short final blocks use an uncaptured target step."""
        n = len(ids)
        if self.pending or start != self.length or not 1 <= n <= self.width or start + n > self.draft.capacity:
            raise ValueError("Unexpected verification block or position")
        if getattr(self, "lookup", None) is not None:
            self.evaluating_ids = tuple(ids)
        # The first step of a request can contain only the anchor. Keep
        # the previous trace for it when every padding position lies in
        # private, uncommitted space. Prefix commit restores the real
        # convolution histories. Causal attention masks the future keys.
        # vLLM sends the first anchor without an offer. Keep the same
        # four-row program that the normal three-offer profile uses, so
        # enabling longer matches cannot change that step's arithmetic.
        if (n == 1 and getattr(self, "gate", 0) and self.width > 4 and "n4" in self.traces
                and start+4 <= self.draft.capacity and os.getenv("INKLING_MTP_REUSE") == "1"):
            self._set_deeper_inputs(start, [*ids, 0, 0, 0])
            out = self._run("n4", None)
            self.pending, self.evaluated = 1, 4
            return ttnn.to_torch(out).reshape(4, -1)[:1, 0].long().tolist()
        if getattr(self, "gate", 0) and n == 2 and (self.traces or not self.traced):
            self._set_pair_inputs(start, ids)
            out = self._run("pair", self._verify_pair)
            self.pending = self.evaluated = 2
            return ttnn.to_torch(out).reshape(2, -1)[:, 0].long().tolist()
        if getattr(self, "gate", 0) and n == 3 and self.width >= 4 and (self.traces or not self.traced):
            self._set_triple_inputs(start, ids)
            out = self._run("triple", self._verify_triple)
            self.pending = self.evaluated = 3
            return ttnn.to_torch(out).reshape(3, -1)[:, 0].long().tolist()
        if getattr(self, "gate", 0) and 4 <= n < self.width and (self.traces or not self.traced):
            self._set_deeper_inputs(start, ids)
            out = self._run(f"n{n}", lambda: self._verify_short(n, *self.deeper[n]))
            self.pending = self.evaluated = n
            return ttnn.to_torch(out).reshape(n, -1)[:, 0].long().tolist()
        evaluated = n
        if (n < self.width and self.traces and start + self.width <= self.draft.capacity
                and os.getenv("INKLING_MTP_REUSE") == "1"):
            evaluated = self.width
            ids = [*ids, *([0] * (evaluated - n))]
        if evaluated != self.width:
            self.close()
        elif not self.traces:
            self.prepare(ids[0])
        self._set_inputs(start, ids)
        if evaluated == self.width:
            out = self._run("verify", self._verify)
        else:
            out, self.tail_taps = self.verifier.evaluate(self.inputs[:n], greedy=True)
        self.pending, self.evaluated = n, evaluated
        return ttnn.to_torch(out).reshape(evaluated, -1)[:n, 0].long().tolist()

    def advance(self, keep, anchor, *, propose=True):
        """The anchor is the next target token, still outside the committed history."""
        n = self.pending
        if not self.length or not (0 <= keep <= n) or (n and not keep and propose):
            raise ValueError("Invalid accepted block length")
        if n:
            sub = {2:"pair", 3:"triple"}.get(self.evaluated, f"n{self.evaluated}" if self.evaluated >= 4 else None)
            shorter = bool(getattr(self, "gate", 0) and self.evaluated < self.width and sub
                           and (sub in self.traces or not self.traced))
            key = (sub + "_commit" if shorter else "commit", keep)
            if (shorter or self.evaluated == self.width) and key in self.traces:
                self._run(key, None)
            else:
                self.verifier.commit(self.evaluated, keep)
        lookup = getattr(self, "lookup", None)
        if lookup is not None and n:
            lookup.extend(self.evaluating_ids[:keep])
            self.evaluating_ids = ()
        pos = self.length + keep
        if n and self.evaluated != self.width and not shorter:
            if keep:
                self.draft.prefill(self.tail_taps, keep, self.length)
            self.tail_taps = None
            keep = 0
        live = min(self.width - 1, self.draft.capacity - pos - 1) if propose else 0
        self.pending = self.evaluated = 0
        if live <= 0:
            if keep:
                self.close()
                self.draft.prefill(self.taps, keep, self.length)
            return []
        if not n and getattr(self.draft, "prompt_tail", None) is not None:
            self.draft.prompt_tail.update(self.draft)
        if not self.traces and self.traced and self.length + self.width <= self.draft.capacity:
            self.prepare(anchor)
        self.draft.meta.submit(self.length, keep, anchor)
        # Choose after accepting the full block, including a boundary
        # crossing where a later target row needs the long cache.
        name, fn = (("draft_prefix", self._draft_prefix)
                    if pos <= getattr(self.draft, "prefix_limit", 0) else ("draft", self._draft))
        candidates = lookup.predict(anchor, live) if lookup is not None else []
        if candidates and self.only_context:
            name, fn = "append", self._append_only
        result = self._run(name, fn) if self.traces else fn()
        self.draft.length = pos
        if candidates:
            self.margins = []
            return candidates
        if getattr(self.draft, "record_margin", False):
            import struct
            if not isinstance(result, (tuple, list)):
                offered = ttnn.to_torch(result)[:, :3].tolist()
                if getattr(self, "shadow", False):
                    self.forecast = offered
                choices = offered[:min(live, self.draft.proposals)]
            elif getattr(self, "shadow", False):
                self.forecast = [ttnn.to_torch(t).reshape(-1).tolist()[:3] for t in result]
                choices = self.forecast[:live]
            else:
                choices = [ttnn.to_torch(t).reshape(-1).tolist()[:3] for t in result[:live]]
            self.margins = [a-b for _, hi, lo in choices
                            for a,b in [struct.unpack("<ff", struct.pack("<II",hi,lo))]]
            if self.gate and len(choices) >= 2:
                if min(self.margins[:2]) < self.gate:
                    choices = choices[:1]
                elif len(choices) >= 3:
                    for depth in range(3, len(choices)+1):
                        if min(self.margins[:depth]) < self.third_gate + 0.5*(depth-3):
                            choices = choices[:depth-1]
                            break
            return [int(row[0]) for row in choices]
        return [int(ttnn.to_torch(token).item()) for token in result[:live]]
