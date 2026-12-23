# SPDX-License-Identifier: MIT
"""Verify independent multi-token blocks, with one committed prefix length per slot.

Each request owns disjoint target and proposal histories. The matrix kernels
process up to sixteen target rows at once. Larger groups split on sequence
boundaries so no history is advanced twice before verification completes.
"""
import os
import time

import torch
import ttnn

from .batched_draft import PackedDraft
from .compact_draft import CompactMTP, _zeros
from .kernels.logit_softcap import greedy_rows
from .multi_stream import copy_host_to_device, grouped_body
from .verify import Verifier, row_transfers


def groups(batch, width, limit=16):
    if not 1 <= batch <= 16 or width not in (2, 3) or limit < width:
        raise ValueError("Unsupported verification width")
    count = limit // width
    if width == 3 and batch > count and batch % count == 1:
        # Keep each sub-batch's projection large enough to amortize the launch.
        parts = (batch + count - 1) // count
        count = (batch + parts - 1) // parts
    return [(start, min(batch, start + count)) for start in range(0, batch, count)]


def verify_capacities(batch, width, spec):
    """Trace a few leading ranges, without moving a request's physical state."""
    if not spec or spec == "0":
        return ()
    sizes = sorted({int(value) for value in spec.replace("+", ",").split(",")})
    if width != 2 or batch > 16 or not sizes or sizes[0] < 1 or sizes[-1] > 16:
        raise ValueError("Expected one proposal and verification counts from 1 to 16")
    return tuple(n for n in sizes if n < batch)


def verify_slots(live, capacities):
    # A scheduler row can refer to any physical history after a remap.
    # Keep every hole below the highest live slot as a rollback-only row.
    end = next((i+1 for i in reversed(range(len(live))) if live[i]), 0)
    return next((n for n in capacities if n >= end), len(live))


def verification_moves(rows, capacities):
    """Fill the smallest capture that covers the live rows, leaving other slots alone."""
    live = sum(map(bool, rows))
    limit = next((n for n in capacities if n >= live), len(rows))
    holes = [i for i in range(limit) if not rows[i]]
    outside = [i for i in range(limit, len(rows)) if rows[i]]
    return list(zip(outside, holes))


class PackedMTP:
    """Fixed group for a concurrent wave of greedy decodes."""

    close = CompactMTP.close
    prefill_guard = CompactMTP.prefill_guard
    _inputs = CompactMTP._inputs
    _capture = CompactMTP._capture
    _run = CompactMTP._run

    host_embed = None

    def __init__(self, slots, template, traced=True, *, solo_offers=1):
        self.slots = list(slots)
        self.match = int(os.getenv("INKLING_DRAFT_MATCH", "0"))
        if self.match and not 4 <= self.match <= 64:
            raise ValueError("INKLING_DRAFT_MATCH takes zero or 4 to 64")
        self.matches = [None] * len(self.slots)
        self.evaluating_ids = ()
        self.batch = len(self.slots)
        self.width = template.proposals + 1
        self.groups = groups(self.batch, self.width)
        self.capacities = verify_capacities(self.batch, self.width, os.getenv("INKLING_MTP_VERIFY_SLOTS", ""))
        self.verified_slots = self.batch
        self.compact_slots = (self.batch == 16 and self.width == 2 and bool(self.capacities)
                              and os.getenv("INKLING_MTP_COMPACT_SLOTS") == "1")
        self.spans = None
        if os.getenv("INKLING_MTP_WIDE_EXPERTS") == "1" and 16 < self.batch*self.width <= 32:
            self.spans = [(lo*self.width, hi*self.width) for lo, hi in self.groups]
            self.groups = [(0, self.batch)]
        if any(not m.long_context or m.pool_global != self.slots[0].pool_global for m in self.slots):
            raise ValueError("Packed verification requires consistent compact caches")
        if len(set(map(id, self.slots))) != self.batch:
            raise ValueError("Slots must have independent recurrent state")
        self.model = self.slots[0]
        self.host_embed = getattr(self.model, "host_embed", None)
        self.device = self.model.mesh_device
        self.traced, self.traces, self.pending = traced, {}, False
        self.row_io = row_transfers(self.model)
        self.draft = PackedDraft(template, self.batch)
        sizes = verify_capacities(self.batch, self.width, os.getenv("INKLING_MTP_DRAFT_SLOTS", ""))
        self.draft_slots = {n: self.draft.leading_slots(n) for n in sizes}
        # A diagnostic for one active request. Retain the same verification
        # and commit path so its outputs can be compared with speculation.
        self.single_target = os.getenv("INKLING_POOL_SINGLE_TARGET") == "1"
        if self.single_target and (solo_offers == 1 or not self.draft_slots):
            raise ValueError("A target-only control needs pooled solo verification and a slot mask")
        self.verifiers = [Verifier(slot) for slot in self.slots]
        self.histories = [v.history for v in self.verifiers]
        self.snapshots = [v.before for v in self.verifiers]
        self.live = [0] * self.batch
        self.tail = None
        self.pages = None
        if self.model.pool_global:
            from .pooled_mtp import VerifyPages
            self.pages = VerifyPages(self.batch, self.model.max_num_blocks,
                                     self.draft.capacity, self.model.block_size)
            self.inputs = []
            for slot in range(self.batch):
                table = ttnn.from_torch(self.pages.tables[slot:slot+1], dtype=ttnn.int32,
                                        layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
                for offset in range(self.width):
                    host = self.model.prepare_decode_inputs_host(
                        torch.tensor([[0]]), torch.tensor([offset]), skip_global_map=True)
                    parts = copy_host_to_device(host[:3], mesh_device=self.device)
                    self.inputs.append((*parts, table))
        else:
            self.inputs = [copy_host_to_device(self._inputs(i % self.width, 0), mesh_device=self.device)
                           for i in range(self.batch*self.width)]
        self.taps = [_zeros(self.device, self.batch*self.width, 2304, ttnn.float32) for _ in range(4)]
        from .kernels.verify_inputs import PackedVerifierInputs
        self.packed_inputs = PackedVerifierInputs.for_model(self.model, self.inputs)
        self.repeat = None
        guard = int(os.getenv("INKLING_REPEAT_GUARD", "0"))
        if guard:
            from .repeat_policy import RepeatHistory
            if (self.pages is None or self.packed_inputs is None or self.width != 2 or not self.match
                    or self.model.vocab_order is None or os.getenv("INKLING_VOCAB_WINNER") != "1"):
                raise ValueError("Repeat guard requires pooled, packed greedy verification with a suffix index")
            mode = os.getenv("INKLING_REPEAT_MODE", "fixed")
            if mode == "adaptive":
                from .token_recovery import AdaptiveHistory
                policy = AdaptiveHistory
            elif mode == "fixed":
                policy = RepeatHistory
            else:
                raise ValueError("Unknown repetition policy")
            self.repeat = [policy(guard) for _ in self.slots]
            print(f"[inkling] generated-token repeat mode is {mode}", flush=True)
            print(f"[inkling] generated-token repeat guard active, n={guard}", flush=True)
        self.solo = None
        self.wire_width = self.width
        self.long_counts = ()
        if self.pages is not None and self.compact_slots and traced:
            from .kernels.attn_waves import allow_long
            if allow_long():
                self.long_counts = tuple(c for c in (*self.capacities, self.batch) if c in (4, 8, 16))
        self.pair_counts = ()
        if (self.long_counts and self.spans and self.width == 2 and os.getenv("INKLING_POOL_GROUP_PAIRS") == "1"
                and os.getenv("INKLING_ATTN_TABLE_SHIFTS") == "1"):
            # Only these trace widths improved both replay and pooled HTTP tests.
            self.pair_counts = tuple(c for c in self.long_counts if c in (8, 16))
        self.pair_report = set(self.pair_counts) if os.getenv("INKLING_CONTEXT_PROGRESS") == "1" else set()
        self.long_report = set(self.long_counts) if os.getenv("INKLING_CONTEXT_PROGRESS") == "1" else set()
        if solo_offers != 1:
            from .pool_solo import PoolSolo
            self.solo = PoolSolo(self, solo_offers)
            self.wire_width = self.solo.width

    def prefill_slot(self, i, tokens, pages, count, start=0, *, prepared=None, image=None, global_page_map=None):
        if self.pending:
            raise ValueError("Cannot prefill while a target block is pending")
        if not getattr(self, "_holding", False):
            self.close()
        if prepared is None:
            from .prompt_features import prompt_features
            taps = prompt_features(self.slots[i])
            options = {"image": image} if image is not None else {}
            if global_page_map is not None:
                options["global_page_map"] = global_page_map
            logits = self.slots[i].prefill(tokens, pages, n_real=count, start=start, taps=taps, **options)
        else:
            if len(prepared) != 5 or not all(x.shape[-2] == prepared[1].shape[-2] >= count
                                              for x in prepared[1:]):
                raise ValueError("Expected four equally padded draft inputs covering the prompt")
            padded = prepared[1].shape[-2]
            # This initial-only shape belongs to the private replay lane,
            # not the scheduler's general bucket list. Its two tap windows
            # enter the same draft ring as the original 4096 + 128 pair.
            short_tail = (padded == 4224 and not start and 4096 < count <= padded
                          and getattr(prepared, "real_rows", None) == count
                          and getattr(self.slots[i], "pool_global", False)
                          and os.getenv("INKLING_POOL_FIRST4224") == "1")
            if padded != count and ((not short_tail and self.slots[i].args.prefill_bucket(count) != padded) or
                    (start + padded > 1024 and not getattr(prepared, "ring_pages_masked", False))):
                raise ValueError("Invalid replay bucket for this prompt length")
            logits, *taps = prepared
        if getattr(self, "match", 0):
            from .verified_suffix import SuffixIndex
            if start == 0:
                self.matches[i] = SuffixIndex(self.match)
            if tokens is not None and self.matches[i] is not None:
                ids = tokens if isinstance(tokens, torch.Tensor) else ttnn.to_torch(tokens)
                self.matches[i].extend(ids.reshape(-1)[:count].tolist())
            else:
                # During a synthetic warm-up there may be no public prompt.
                self.matches[i] = None
        if self.repeat is not None:
            self.repeat[i].reset()
        self.draft.prefill(i, taps, count, start)
        return logits

    def _bind_pages(self, maps):
        # During capture the page table points entirely at scratch, even
        # when real requests have already been prefilled.
        live = self.live if maps is not None else [0] * self.batch
        if maps is None:
            maps = [None] * self.batch
        for slot in self.pages.update(self.draft.lengths, live, maps):
            host = ttnn.from_torch(self.pages.tables[slot:slot+1], dtype=ttnn.int32,
                                   layout=ttnn.ROW_MAJOR_LAYOUT)
            ttnn.copy_host_to_device_tensor(host, self.inputs[slot*self.width][3])
        return live

    def _set_inputs(self, ids, maps=None):
        if len(ids) != self.batch or any(len(x) != self.width for x in ids):
            raise ValueError("Expected complete verification blocks for all slots")
        if self.pages is not None:
            live = self._bind_pages(maps)
            forbidden = None
            if self.repeat is not None and maps is not None:
                forbidden = []
                for i, row in enumerate(ids):
                    n = min(live[i], len(row))
                    forbidden.extend(self.repeat[i].preview(row[:n]))
                    forbidden.extend([()] * (len(row) - n))
            values = [(token, pos+j, pos+j if n else j)
                      for pos, row, n in zip(self.draft.lengths, ids, live)
                      for j, token in enumerate(row)]
            if (host := self.host_embed) is not None:
                lines = host.verify_rows([item[0] for item in values])
                values = [(i, offset, position) for i, (_, offset, position) in zip(lines, values, strict=True)]
            if self.packed_inputs is not None:
                self.packed_inputs.submit(values, forbidden)
            else:
                for (token, offset, position), target in zip(values, self.inputs):
                    parts = self.model.prepare_decode_inputs_host(
                        torch.tensor([[token]]), torch.tensor([offset]), skip_global_map=True)
                    absolute = ttnn.from_torch(torch.tensor([[position]], dtype=torch.int32),
                                               dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
                    copy_host_to_device((parts[0], absolute, parts[2]), target[:3])
            return
        if self.packed_inputs is not None:
            if self.at_edge():
                raise ValueError("Verification block outside the draft context")
            self.packed_inputs.submit([(token, self.draft.lengths[i]+j)
                                       for i,row in enumerate(ids) for j,token in enumerate(row)])
            return
        for i, row in enumerate(ids):
            start = self.draft.lengths[i]
            if start + self.width > self.draft.capacity:
                raise ValueError("Verification block outside the draft context")
            for j, token in enumerate(row):
                copy_host_to_device(self._inputs(start+j, token), self.inputs[i*self.width+j])

    def _verify(self, count=None):
        count = self.batch if count is None else count
        if self.packed_inputs is not None:
            self.packed_inputs.expand()
        for h, before in zip(self.histories[:count], self.snapshots[:count]):
            h.save(before)
        features, result = [], []
        work, spans = self.groups, self.spans
        if count < self.batch:
            work = groups(count, self.width)
            spans = None
            if self.spans and len(work) > 1:
                spans = [(lo*self.width, hi*self.width) for lo, hi in work]
                work = [(0, count)]
        for lo, hi in work:
            block = self.inputs[lo*self.width:hi*self.width]
            layers = [slot for slot in self.slots[lo:hi] for _ in range(self.width)]
            taps = []
            hidden = grouped_body(layers, block, taps=taps, row_io=self.row_io, spans=spans)
            exclude = None if self.repeat is None else (self.packed_inputs.control, lo * self.width)
            result.append(self.model._token_ids(hidden, greedy_rows, exclude=exclude))
            if len(taps) != 4:
                raise ValueError("Missing target taps")
            features.append(taps)
        for dst, sources in zip(self.taps, zip(*features)):
            x = sources[0] if len(sources) == 1 else ttnn.concat(list(sources), dim=2)
            if count < self.batch:
                # The draft reads fixed-stride taps and commits zero tokens
                # for every inactive suffix slot.
                x = ttnn.pad(x, [(0,0), (0,0), (0,(self.batch-count)*self.width), (0,0)], 0.)
            ttnn.assign(x, dst)
        return result

    def _commit(self, keeps, count=None, *, first=0):
        count = self.batch if count is None else count
        if any(keeps[count:]):
            raise ValueError("Cannot commit an unverified slot")
        for slot, (h, before, keep) in enumerate(zip(self.histories, self.snapshots, keeps, strict=True)):
            if slot == count:
                break
            if slot < first or keep == self.width:
                continue
            key = ("commit", slot, keep)
            if key in self.traces:
                self._run(key, None)
            else:
                h.commit_prefix(before, self.width, keep)

    def _capture_commits(self):
        # The snapshots and the states they restore live for the lifetime
        # of this verifier. Partial acceptance used to rebuild all per-core
        # descriptors in Python for each rejected proposal on each request.
        # Replayed pause restores must include holes left by remapping.
        # An unverified suffix never needs a restore.
        if os.getenv("INKLING_MTP_COMMIT_TRACE") != "1":
            return
        keeps = [self.width - 1]
        if os.getenv("INKLING_MTP_PAUSE_TRACE") == "1":
            keeps.append(0)
        for i, (history, before) in enumerate(zip(self.histories, self.snapshots, strict=True)):
            if history.compact:
                for keep in keeps:
                    self._capture(("commit", i, keep),
                                  lambda h=history, b=before, k=keep: h.commit_prefix(b, self.width, k))

    def _draft(self):
        return self.draft.step(self.taps)

    def _draft_prefix(self):
        return self.draft.step(self.taps, prefix=True)

    def _draft_shapes(self, prefix=False):
        tag = "draft_prefix" if prefix else "draft"
        yield tag, self._draft_prefix if prefix else self._draft
        for n, view in getattr(self, "draft_slots", {}).items():
            yield (tag, n), lambda v=view: self.draft.step(self.taps, prefix=prefix, leading=v)

    def use_prefix(self):
        return self.draft.prefix_limit > 0 and max(self.draft.lengths) <= self.draft.prefix_limit

    def pack_active(self, streams, layout, rows):
        """Move both sides of a complete sequence before the next verification.

        Inactive slots can still hold a paused request, a partial prefill or
        an outstanding proposal. Exchange the contents of the fixed buffers
        so those requests can resume without recapturing the traces.
        """
        if self.pending:
            raise ValueError("Cannot move a pending target block")
        if not self.traces or self.at_edge():
            return
        from .kernels import draft_swap
        for src, dst in verification_moves(rows, self.capacities):
            streams.exchange(src, dst, layout)
            draft_swap.swap(self.draft, src, dst)
            # The next observe() replaces all per-step inputs, snapshots
            # and taps. The draft metadata gets rebuilt on advance().
            if self.repeat is not None:
                self.repeat[src], self.repeat[dst] = self.repeat[dst], self.repeat[src]
            for values in (self.draft.lengths, self.matches, rows):
                values[src], values[dst] = values[dst], values[src]

    def prepare(self, anchors):
        if not self.traced or self.traces or self.at_edge():
            return
        t0 = time.perf_counter()
        if self.compact_slots:
            # Allocate both swap programs before scratch addresses become
            # part of a capture. Two exchanges restore the live draft.
            from .kernels import draft_swap, page_swap
            page_swap.warm(self.device)
            draft_swap.swap(self.draft, 0, 1)
            draft_swap.swap(self.draft, 0, 1)
        self._set_inputs([[t]*self.width for t in anchors])
        zeros = [0] * self.batch
        self.draft.submit(zeros, anchors)
        self._verify()
        for keep in range(1, self.width):
            self._commit([keep] * self.batch)
        self._commit(zeros)
        for count in self.capacities:
            self._verify(count)
            self._commit(zeros, count)
        if self.long_counts:
            from .kernels.attn_waves import capture_long
            for count in self.long_counts:
                capture_long(self._verify, count)
                self._commit(zeros, count)
        if self.pair_counts:
            from .kernels.attn_waves import capture_group
            for count in self.pair_counts:
                capture_group(self._verify, count)
                self._commit(zeros, count)
        for _, run in self._draft_shapes():
            run()
        if self.draft.prefix_limit:
            # Capture both strides, even if the initial prompts are long.
            # A zero commit only writes proposal scratch, never live KV.
            self.draft.meta.submit([(0, 0, a) for a in anchors])
            for _, run in self._draft_shapes(prefix=True):
                run()
            self.draft.submit(zeros, anchors)
        if self.solo is not None:
            self.solo.prepare(capture=False)
        ttnn.synchronize_device(self.device)
        self._capture("verify", self._verify)
        for count in self.capacities:
            self._capture(("verify", count), lambda n=count: self._verify(n))
        for count in self.long_counts:
            self._capture(("verify-long", count), lambda n=count: capture_long(self._verify, n))
        for count in self.pair_counts:
            self._capture(("verify-pair", count), lambda n=count: capture_group(self._verify, n))
        for tag, run in self._draft_shapes():
            self._capture(tag, run)
        if self.draft.prefix_limit:
            self.draft.meta.submit([(0, 0, a) for a in anchors])
            for tag, run in self._draft_shapes(prefix=True):
                self._capture(tag, run)
            self.draft.submit(zeros, anchors)
        self._capture_commits()
        self._commit(zeros)
        if self.solo is not None:
            self.solo.prepare(capture=True)
        ttnn.synchronize_device(self.device)
        print(f"[packed] captured {self.batch} x {self.width} in {time.perf_counter()-t0:.2f}s", flush=True)

    def at_edge(self):
        # Pooled padding has a private scratch page even at the context limit.
        return getattr(self, "pages", None) is None and any(
            n + self.width > self.draft.capacity for n in self.draft.lengths)

    def observe(self, ids, *, maps=None):
        """A shorter row has fewer candidate tokens. An empty row is paused.

        A padded anchor can only touch future KV rows and transient state.
        It never contributes a committed token, proposal or persistent tap.
        """
        if self.pending or len(ids) != self.batch:
            raise ValueError("Expected one candidate list per physical slot after commit")
        self.live = list(map(len, ids))
        raw = getattr(self.model, "sample_lookup", None) is not None
        if raw:
            from .target_words import ingest
            self.sample_rows = {}
        if getattr(self, "match", 0):
            self.evaluating_ids = [tuple(row) for row in ids]
        solo = getattr(self, "solo", None)
        if any(n > (solo.width if solo and i == 0 else self.width) or (n and not pos)
               or pos+n > self.draft.capacity
               for i, (pos, n) in enumerate(zip(self.draft.lengths, self.live))):
            raise ValueError("Invalid live slot block")
        if self.at_edge():
            # A padded verification past the end of a private page table
            # would overwrite real keys. Evaluate exactly the live columns.
            self.close()
            self.tail = []
            result = []
            for i, (v, row) in enumerate(zip(self.verifiers, ids)):
                if not row:
                    self.tail.append(None)
                    result.append([])
                    continue
                block = self.inputs[i*self.width:i*self.width+len(row)]
                for j, token in enumerate(row):
                    copy_host_to_device(self._inputs(self.draft.lengths[i]+j, token), block[j])
                tokens, features = v.evaluate(block, greedy=True)
                self.tail.append(features)
                if raw:
                    ids_out = ingest(self, [ttnn.to_torch(tokens)], i, len(row))
                    result.append(ids_out[:, 0].tolist())
                else:
                    result.append(ttnn.to_torch(tokens)[:, 0].long().tolist())
            self.pending = True
            return result
        if self.traced and not self.traces:
            self.prepare([row[0] if row else 0 for row in ids])
        if self.pages is not None and maps is None:
            raise ValueError("Missing scheduler table for pooled verification")
        if solo is not None and self.live[0] and not any(self.live[1:]):
            self._bind_pages(maps)
            result = solo.observe(ids[0])
            self.verified_slots = 0
            self.pending = True
            return [result] + [[] for _ in range(self.batch-1)]
        # Bind the complete live range even when only the first two rows
        # participate in the packed trace. The solo trace shares its table.
        extended = solo is not None and self.live[0] > self.width
        short = [list(row) + [0] * (self.width-len(row)) for row in ids]
        if extended:
            short[0] = short[0][:self.width]
        self._set_inputs(short, maps)
        count = self.verified_slots = verify_slots(self.live, self.capacities) if self.capacities else self.batch
        tag = ("verify", count) if count < self.batch else "verify"
        if count in getattr(self, "long_counts", ()):
            from .kernels.attn_waves import busy_history
            if busy_history(self.draft.lengths, self.live, count):
                tag = ("verify-long", count)
        if count in getattr(self, "pair_counts", ()):
            from .kernels.attn_waves import group_pair_safe
            if group_pair_safe(self.draft.lengths, self.live, count):
                tag = ("verify-pair", count)
                if count in self.pair_report:
                    self.pair_report.remove(count)
                    print(f"[packed] paired global attention at {count} slots", flush=True)
        if tag == ("verify-long", count) and count in self.long_report:
            self.long_report.remove(count)
            print(f"[packed] long verification at {count} slots", flush=True)
        result = self._run(tag, lambda: self._verify(count))
        self.pending = True
        if raw:
            rows = ingest(self, [ttnn.to_torch(x) for x in result], 0, self.width)[:, 0]
        else:
            rows = torch.cat([ttnn.to_torch(x)[:, 0].long() for x in result], dim=0)
        result = rows.reshape(count, self.width).tolist() + [[] for _ in range(self.batch-count)]
        if extended:
            # Other requests joined between proposing and verifying. Rewind
            # just slot zero, then evaluate its full outstanding block. All
            # KV writes here are to its own uncommitted positions.
            self._commit([0]*self.batch, 1)
            result[0] = solo.observe(ids[0])
        return result

    def advance(self, keeps, anchors, *, active=None):
        self.paired_offer = None
        if len(keeps) != self.batch or len(anchors) != self.batch:
            raise ValueError("Missing slot acceptance information")
        target_only = (getattr(self, "single_target", False) and active is not None
                       and len(active) == self.batch and active[0] and not any(active[1:]))
        initial = not self.pending
        if self.pending:
            if any(not 0 <= keep <= n for keep, n in zip(keeps, self.live)):
                raise ValueError("Invalid accepted prefix")
            if getattr(self, "match", 0):
                for i, keep in enumerate(keeps):
                    if keep and self.repeat is not None:
                        self.repeat[i].extend(self.evaluating_ids[i][:keep])
                    if keep and self.matches[i] is not None:
                        self.matches[i].extend(self.evaluating_ids[i][:keep])
                self.evaluating_ids = ()
            if self.tail is not None:
                for i, (n, keep) in enumerate(zip(self.live, keeps)):
                    if n:
                        self.verifiers[i].commit(n, keep)
                    if keep:
                        self.draft.prefill(i, self.tail[i], keep, self.draft.lengths[i])
                self.tail = None
                keeps = [0] * self.batch
            elif getattr(self, "solo", None) is not None and self.solo.pending:
                alone = self.verified_slots == 0
                offers = self.solo.advance(keeps[0], anchors[0],
                                           propose=alone and bool(keeps[0]) and not target_only)
                if alone:
                    self.pending = False
                    return [offers] + [[] for _ in range(self.batch-1)]
                # Slot zero has written its accepted prefix through the
                # shared draft store. All peers use their ordinary taps.
                keeps = [0, *keeps[1:]]
                self._commit(keeps, self.verified_slots, first=1)
            else:
                self._commit(keeps, getattr(self, "verified_slots", self.batch))
        elif any(keeps):
            raise ValueError("Initial proposals have no committed inputs")
        self.pending = False
        if self.traced and not self.traces:
            self.prepare(anchors)
        if target_only and initial:
            # No committed inputs yet. Even the first proposal after prefill
            # would otherwise involve a normal speculative verification.
            return [[] for _ in range(self.batch)]
        if (host := self.host_embed) is not None:
            host.draft_rows(anchors)
        self.draft.submit(keeps, anchors)
        # Evaluate after commit. A two-row acceptance can cross the
        # boundary, and a recycled slot can return the group to short mode.
        if self.use_prefix():
            name, fn = "draft_prefix", self._draft_prefix
        else:
            name, fn = "draft", self._draft
        if active is not None and getattr(self, "draft_slots", None):
            # Slot 0 can have token ID zero. Use scheduler activity, never
            # the token value. The wide store still commits all accepted rows.
            n = verify_slots(active, self.draft_slots)
            if n in self.draft_slots:
                prefix = name == "draft_prefix"
                name = (name, n)
                fn = lambda: self.draft.step(self.taps, prefix=prefix, leading=self.draft_slots[n])
        ids = self._run(name, fn) if self.traces else fn()
        guesses = torch.stack([ttnn.to_torch(x)[:, 0].long() for x in ids], 1).tolist()
        if getattr(self, "match", 0):
            for i, index in enumerate(self.matches[:len(guesses)]):
                if index is not None:
                    guesses[i] = index.predict(anchors[i], self.width-1) or guesses[i]
        return guesses + [[] for _ in range(self.batch - len(guesses))]
