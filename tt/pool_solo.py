# SPDX-License-Identifier: MIT
"""Extra offers on the first physical slot of a shared KV pool.

The scheduler can start a second decode before an earlier solo offer has
been scored. In that case the packed step evaluates the peers, and a
separate target step evaluates the outstanding long offer. Only one set
of convolution, KV, draft and suffix histories exists for the request.
"""
from copy import copy
import os
import struct
from weakref import proxy

import torch
import ttnn

from .batched_draft import PartialOffers
from .compact_draft import _zeros
from .kernels.draft_batch import BatchMetadata
from .kernels.verify_inputs import PackedVerifierInputs
from .multi_stream import copy_host_to_device
from .kernels.attn_waves import LONG_AT, capture_long, capture_pair, pair_widths, solo_trace


class PoolSolo:
    """Trace the extra target widths and a one-sequence draft on the live pool."""

    def __init__(self, engine, offers):
        from .pool_offer import hit_threshold
        self.min_hit = hit_threshold(os.getenv("INKLING_POOL_MIN_HIT", "0"))
        self.width = offers + 1
        self.policy = os.getenv("INKLING_POOL_OFFER_POLICY", "threshold")
        if self.policy not in ("threshold", "calibrated", "peak", "staged"):
            raise ValueError("INKLING_POOL_OFFER_POLICY must be threshold, calibrated, peak or staged")
        if (offers not in (3, 7) or engine.batch != 16 or engine.width != 2 or engine.pages is None
                or engine.packed_inputs is None or not engine.compact_slots):
            raise ValueError("Pooled solo verification needs 16 compact slots and packed inputs")
        self.engine = proxy(engine)
        self.report = os.getenv("INKLING_CONTEXT_PROGRESS") == "1"
        self.calls = self.accepted = self.mixed = 0
        self.pending = 0
        self.long_report = self.report
        self.long_at = LONG_AT if engine.long_counts and self.width == 8 else None
        self.pair_widths = pair_widths() if self.long_at is not None else ()
        self.pair_report = self.report and bool(self.pair_widths)
        self.verifier = engine.verifiers[0]
        if not self.verifier.history.compact:
            raise ValueError("Wide offers require compact rollback")
        self.minimum = float(os.getenv("INKLING_MTP_MIN_MARGIN", "0.5"))
        self.third = float(os.getenv("INKLING_MTP_THIRD_MARGIN", "1.0"))
        if not 0 <= self.minimum <= self.third < float("inf"):
            raise ValueError("Invalid proposal margins")
        model = engine.model
        self.inputs = []
        table = engine.inputs[0][3]
        for j in range(self.width):
            raw = model.prepare_decode_inputs_host(torch.tensor([[0]]), torch.tensor([j]), skip_global_map=True)
            tensors = copy_host_to_device(raw[:3], mesh_device=engine.device)
            self.inputs.append((*tensors, table))
        # Suffix matches and staged proposals can use eight verification
        # rows. Only the confirmed prefix ever enters the cache.
        self.sizes = (2, 3, 4) if offers == 3 else (2, 3, 4, 8)
        self.controls = {n: PackedVerifierInputs.for_model(model, self.inputs[:n]) for n in self.sizes}
        self.taps = [_zeros(engine.device, self.width, 2304, ttnn.float32) for _ in range(4)]
        self.pad = {n: _zeros(engine.device, self.width-n, 2304, ttnn.float32)
                    for n in self.sizes if n < self.width}

        # Reuse the leading-slot views, including the parent KV pitch. The
        # control words and rotary lookups have a separate, wider live count.
        parent = engine.draft
        d = self.draft = copy(engine.draft_slots[1])
        if self.policy == "staged" and not (
                offers == 7 and parent.prefix_limit and d.rank == 256
                and os.getenv("INKLING_DRAFT_JOIN") == "1" and os.getenv("INKLING_DRAFT_CORRECTION") == "1"):
            raise ValueError("Staged prediction needs seven solo slots, a short draft and joined corrections")
        d.proposals = 3
        d.record_margin = True
        d.meta = BatchMetadata(parent.meta.table, parent.capacity, self.width, 1, parent.meta.window,
                               int(os.getenv("INKLING_DRAFT_K_CHUNK", "32")), local_ring=parent.meta.local_ring,
                               angle_page=parent.meta.angle_page)
        if d.meta.pitches() != parent.meta.pitches():
            raise ValueError("The leading draft must use the shared KV stride")
        if parent.prefix_limit:
            d.prefix_meta = d.meta.prefix(parent.prefix_meta.pitch)
        # Refresh the leading slot from confirmed state on every use. The
        # shorter layout needs no metadata during swaps or prefix restores.
        from .pool_offer import short_draft_limit
        pitch = int(os.getenv("INKLING_DRAFT_SHORT_PITCH") or 0)
        self.short_limit = short_draft_limit(
            pitch, int(os.getenv("INKLING_DRAFT_K_CHUNK", "32")),
            d.prefix_meta.pitches() if parent.prefix_limit else ())
        if self.short_limit:
            self.short_meta = d.meta.prefix(pitch)
            self.short_kv = [tuple(ttnn.zeros((1, 8, pitch, 128), dtype=ttnn.bfloat16, device=engine.device,
                                               layout=ttnn.TILE_LAYOUT) for _ in range(2)) for _ in range(3)]

    def _anchor(self):
        from .pool_offer import anchor_only
        with anchor_only():
            return self._verify(2)

    def _verify(self, n):
        self.controls[n].expand()
        direct = os.getenv("INKLING_TAP_DIRECT") == "1"
        exclude = None if self.engine.repeat is None else (self.controls[n].control, 0)
        result, taps = self.verifier.evaluate(self.inputs[:n], greedy=True, split_taps=direct, exclude=exclude)
        if direct or os.getenv("INKLING_TAP_COPY") == "1":
            from .kernels.tap_copy import copy_prefix
            if copy_prefix(taps, self.taps, n, self.width):
                return result
        if direct:
            # Unsupported dtype, width or memory layout. Rebuild the
            # original dense features for the standard copy path.
            taps = [ttnn.concat(t, dim=2) if isinstance(t, list) else t for t in taps]
        for src, dst in zip(taps, self.taps, strict=True):
            if n < self.width:
                src = ttnn.concat([src, self.pad[n]], dim=2)
            ttnn.assign(src, dst)
        return result

    def _draft(self, mode, *, stage_full=False):
        d = self.draft
        prefix = mode in ("short", "prefix")
        meta = self.short_meta if mode == "short" else d.prefix_meta if prefix else d.meta
        meta.prepare()
        # Write through the parent. A leading view of the last anchor
        # would only update a slice and leave the next packed draft stale.
        parent = self.engine.draft
        parent._append(self.taps, meta.context, meta.control)
        if mode == "append":
            return None
        d = copy(d)
        d.last = parent.last[:, :, :1, :]
        # The paired document experiment can request a separate full-context trace.
        staged = (prefix or stage_full) and self.policy == "staged"
        if staged:
            d.proposals = 7
        if mode == "short":
            from .kernels.draft_batch import short_view
            short_view(d.prefix_kv, self.short_kv, self.short_limit)
            return d._predict(meta, self.short_kv, join=True, staged=staged)
        return d._predict(meta, d.prefix_kv if prefix else d.kv, join=True, staged=staged)

    def prepare(self, capture):
        e = self.engine
        def record(key, run):
            if capture:
                e._capture(key, run)
                return e.traces[key][1]
            return run()
        # During capture absolute global positions refer only to the
        # permanent per-slot scratch page. Sliding writes follow the real
        # frontier and cannot replace any of the last 1,024 rows.
        pos = e.draft.lengths[0]
        for n in self.sizes:
            self.controls[n].submit([(0, pos+j, j) for j in range(n)])
            if n == 2 and self.min_hit:
                record(("solo-anchor", n), self._anchor)
                if not capture:
                    self.verifier.commit(n, 0)
            if n in self.pair_widths:
                record(("solo-pair", n), lambda n=n: capture_pair(self._verify, n))
                if not capture:
                    self.verifier.commit(n, 0)
            if n == 8 and self.long_at is not None:
                record(("solo-long", n), lambda n=n: capture_long(self._verify, n))
                # Restore after eager warm-up before taking another snapshot.
                if not capture:
                    self.verifier.commit(n, 0)
            if n == 3 and self.long_at is not None:
                # This width gains at long context without requiring
                # another program at short context. One trace covers both.
                record(("solo", n), lambda n=n: capture_long(self._verify, n))
            else:
                record(("solo", n), lambda n=n: self._verify(n))
            # Restore the original snapshot last.
            for k in (*range(1, n), 0):
                record(("solo-commit", n, k), lambda n=n, k=k: self.verifier.commit(n, k))
        self.draft.meta.submit(0, 0, 0)
        for mode in ("append", "full", "prefix", "short"):
            if mode == "short" and not self.short_limit:
                continue
            if mode == "prefix" and not self.draft.prefix_limit:
                continue
            result = record(("solo-draft", mode), lambda mode=mode: self._draft(mode))
            if isinstance(result, PartialOffers):
                record(("solo-more", mode), lambda result=result: self.draft.finish_proposals(result))

    def observe(self, ids):
        n = next(k for k in self.sizes if k >= len(ids))
        pos = self.engine.draft.lengths[0]
        padded = [*ids, *([0]*(n-len(ids)))]
        if (host := getattr(self.engine.model, "host_embed", None)) is not None:
            padded = host.verify_rows(padded)
        forbidden = None
        if self.engine.repeat is not None:
            forbidden = self.engine.repeat[0].preview(ids) + [()] * (n - len(ids))
        self.controls[n].submit([(token, pos+j) for j, token in enumerate(padded)], forbidden)
        key = solo_trace(pos, n, self.long_at, self.pair_widths)
        if self.min_hit and len(ids) == 1 and key == "solo":
            key = "solo-anchor"
        if key == "solo-long" and self.long_report:
            self.long_report = False
            print("[solo] long verification at 8 rows", flush=True)
        if key == "solo-pair" and self.pair_report:
            self.pair_report = False
            print(f"[solo] paired global attention at {n} rows", flush=True)

        def eager():
            if key == "solo-anchor":
                return self._anchor()
            if key == "solo-pair":
                return capture_pair(self._verify, n)
            if key == "solo-long" or (n == 3 and self.long_at is not None):
                return capture_long(self._verify, n)
            return self._verify(n)

        result = self.engine._run((key, n), eager)
        self.pending = n
        if getattr(self.engine.model, "sample_lookup", None) is not None:
            from .target_words import ingest
            rows = ingest(self.engine, [ttnn.to_torch(result)], 0, n)
            return rows[:len(ids), 0].tolist()
        return ttnn.to_torch(result)[:len(ids), 0].long().tolist()

    def advance(self, keep, anchor, *, propose):
        e, d = self.engine, self.draft
        n = self.pending
        if self.report:
            mixed = e.verified_slots != 0
            self.calls += 1
            self.accepted += keep
            self.mixed += int(mixed)
            if (mixed and self.mixed <= 10) or self.calls % 256 == 0:
                print(f"[solo] blocks={self.calls} committed={self.accepted} joined={self.mixed} "
                      f"last_width={n} keep={keep}", flush=True)
        if keep < n:
            e._run(("solo-commit", n, keep), lambda: self.verifier.commit(n, keep))
        self.pending = 0
        start = e.draft.lengths[0]
        pos = start + keep
        limit = min(self.width-1, d.capacity-pos-1) if propose else 0
        index = e.matches[0]
        hits = index.predict(anchor, limit) if index is not None and limit > 0 else []
        from .pool_offer import draft_mode
        mode = draft_mode(pos, d.prefix_limit, self.short_limit, bool(hits) or limit <= 0)
        if mode != "append" and (host := getattr(e.model, "host_embed", None)) is not None:
            host.draft_rows([anchor])
        d.meta.submit(start, keep, anchor)
        result = e._run(("solo-draft", mode), lambda: self._draft(mode))
        e.draft.lengths[0] = pos
        if mode == "append":
            return hits
        partial = isinstance(result, PartialOffers)
        if partial:
            # Never read a later ID or margin until this step's second
            # trace has written it. The table is reused across requests.
            choices = ttnn.to_torch(result.table)[:min(3, limit), :4].tolist()
        elif isinstance(result, (tuple, list)):
            choices = [ttnn.to_torch(x).reshape(-1).tolist()[:4] for x in result[:limit]]
        else:
            choices = ttnn.to_torch(result)[:limit, :4].tolist()
        scores = [struct.unpack("<ff", struct.pack("<II", hi, lo)) for _, hi, lo, *_ in choices]
        if self.policy in ("peak", "staged"):
            from .pool_offer import peak_prefix, try_extension, keep_extension
            threshold = self.min_hit if solo_trace(pos, 2, self.long_at, self.pair_widths) == "solo" else 0.
            count, survival = peak_prefix(scores, min_hit=threshold)
            if partial and try_extension(count, survival, limit):
                extra = e._run(("solo-more", mode), lambda: d.finish_proposals(result))
                later = ttnn.to_torch(extra)[3:7, :4].tolist()
                more = [struct.unpack("<ff", struct.pack("<II", hi, lo)) for _, hi, lo, *_ in later]
                if keep_extension(survival, more):
                    choices.extend(later)
                    count = 7
        else:
            count = self.proposal_count([hi - lo for hi, lo in scores])
        if os.getenv("INKLING_SAMPLE_PAIR"):
            e.paired_offer = [(a, b, *struct.unpack("<ff", struct.pack("<II", hi, lo)))
                              for a, hi, lo, b in choices[:count]]
        return [int(row[0]) for row in choices[:count]]

    def proposal_count(self, margins):
        if self.policy == "calibrated":
            from .pool_offer import calibrated_count
            return calibrated_count(margins)
        if len(margins) >= 2 and min(margins[:2]) < self.minimum:
            return 1
        if len(margins) >= 3 and min(margins[:3]) < self.third:
            return 2
        return len(margins)
