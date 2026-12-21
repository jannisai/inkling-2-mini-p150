"""DSpark draft and target verification for the TT vLLM plugin."""
from dataclasses import dataclass
import os

import torch
import ttnn
from vllm_tt_plugin.spec_decode import (
    ACCEPT_MODE_ARGMAX_IDS, DRAFTER_STATE_INTERNAL, DraftOutput, SpecPlan, SpecReject,
    VerifyOutput, check_spec_side_tensors,
)

from .draft import Draft
from .verify import Verifier


def plan(vllm_config, max_num_seqs, requested_k):
    pooled = os.getenv("INKLING_POOL_GLOBAL_KV") == "1"
    if pooled and (max_num_seqs != 16 or requested_k not in (1, 3, 7)
                   or str(requested_k) != os.getenv("INKLING_POOL_SOLO", "1")):
        return SpecReject("Pooled DSpark requires 16 slots and the configured solo width")
    if max_num_seqs != 1 and not (
            max_num_seqs in (2, 4, 8, 16) and os.getenv("INKLING_LONG_CONTEXT") == "1"
            and os.getenv("INKLING_PACKED_MTP") == "1"):
        return SpecReject("DSpark needs compact state for each concurrent request")
    three = (max_num_seqs == 1 and os.getenv("INKLING_POOL_GLOBAL_KV") != "1"
             and all(os.getenv(name) == "1" for name in ("INKLING_LONG_CONTEXT", "INKLING_PACKED_MTP",
                                                         "INKLING_VERIFY_FOUR", "INKLING_MTP_HISTORY")))
    extended = three and os.getenv("INKLING_VERIFY_EIGHT") == "1" and os.getenv("INKLING_DRAFT_PREDICTIONS") == "1"
    supported = tuple(range(1, 8)) if extended else (1, 2, 3) if three else (1, 2)
    if pooled and requested_k > 1:
        supported = (requested_k,)
    if requested_k not in supported:
        return SpecReject("Unsupported draft length for this history transaction", supported_k=supported)
    if getattr(vllm_config.cache_config, "enable_prefix_caching", False):
        return SpecReject("The draft context currently needs the full prompt for each new request")
    return SpecPlan(effective_k=requested_k, lanes_per_request=1,
                    extra_bytes_per_seq=(112 if pooled else 40) << 20,
                    extra_bytes_per_token=1024 if pooled else 2 * 3 * 2 * 8 * 128 * 2,
                    accept_modes=(ACCEPT_MODE_ARGMAX_IDS,), drafter_state=DRAFTER_STATE_INTERNAL,
                    supports_narrow_decode=False)


@dataclass
class TargetBlock:
    start: int
    width: int
    taps: list


class SpeculativeStream:
    def __init__(self, model):
        self.target = model
        self.draft = Draft(model, os.getenv("INKLING_DRAFT_CHECKPOINT", "/opt/inkling/draft-checkpoint"))
        self.verifier = Verifier(model)
        self.pending = None

    def prefill(self, tokens, pages, count, capture, *, image=None):
        self.pending = None
        self.draft.reset()
        taps = []
        logits = self.target.prefill(tokens, pages, n_real=count, capture=capture, taps=taps, **({"image": image} if image is not None else {}))
        self.draft.append(taps, count)
        return logits

    def commit(self, block, kept):
        if block is not self.pending or not 0 <= kept <= block.width:
            raise ValueError("Acceptance does not describe the outstanding target verification")
        self.verifier.commit(block.width, kept)
        if kept:
            self.draft.append(block.taps, kept)
        self.pending = None

    def verify(self, tokens, positions, pages, num_valid, accepted, mode):
        if mode != ACCEPT_MODE_ARGMAX_IDS:
            raise ValueError(f"Unsupported verify mode {mode}")
        rows, width = tokens.shape
        check_spec_side_tensors(num_valid, accepted, rows, width - 1)
        if rows != 1 or not 1 <= width <= 3:
            raise ValueError("Expected one anchor with up to two proposals")
        chosen = torch.zeros_like(tokens, dtype=torch.int32)
        start = int(positions.reshape(rows, -1)[0, 0])
        if start < 0:
            return VerifyOutput(spec_mode=mode, argmax_ids=chosen)
        if self.pending is not None:
            self.commit(self.pending, start - self.pending.start)
        if start != self.draft.length:
            raise ValueError(f"Target position {start} differs from confirmed draft context {self.draft.length}")
        live = 1 + int(num_valid[0])
        inputs = [self.target.prepare_inputs_decode(tokens[:, i:i+1], torch.tensor([start+i]), pages)
                  for i in range(live)]
        logits, taps = self.verifier.evaluate(inputs)
        chosen[0, :live] = ttnn.to_torch(logits).reshape(live, -1).argmax(-1).int()
        self.pending = TargetBlock(start, live, taps)
        return VerifyOutput(spec_mode=mode, argmax_ids=chosen, hidden=self.pending)

    def propose(self, k, tokens, positions, counts, hidden):
        offered = torch.zeros(1, dtype=torch.int32)
        proposal = torch.full((1, k), -1, dtype=torch.int32)
        count = int(counts[0])
        if count < 1 or int(positions[0, 0]) < 0:
            return DraftOutput(draft_token_ids=proposal, num_valid=offered)
        pos = int(positions[0, count-1])
        if hidden is not None:
            self.commit(hidden, pos - hidden.start)
        if pos != self.draft.length:
            raise ValueError(f"Proposal anchor {pos} differs from confirmed draft context {self.draft.length}")
        k_live = min(k, self.target.args.max_seq_len - pos - 1)
        if k_live > 0:
            anchor = ttnn.from_torch(tokens[0, count-1:count].int().reshape(1,1), device=self.target.mesh_device,
                                      dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
            for i, token in enumerate(self.draft.propose(anchor, k_live)):
                proposal[0, i] = int(ttnn.to_torch(token).item())
            offered[0] = k_live
        return DraftOutput(draft_token_ids=proposal, num_valid=offered)


class CompactSpeculativeStream:
    """Adapter for the plugin's greedy accept walk. The state stays with the model."""

    def __init__(self, model, proposals):
        from .compact_draft import CompactMTP
        root = os.getenv("INKLING_DRAFT_CHECKPOINT", "/opt/inkling/draft-checkpoint")
        self.engine = CompactMTP(model, root, proposals)
        self.blocks = self.committed = 0

    def prefill(self, tokens, pages, count, capture, start=0, *, prepared=None, image=None):
        if not start:
            if self.blocks:
                print(f"[mtp] last request: {self.committed} accepted inputs over {self.blocks} verifications",
                      flush=True)
            self.blocks = self.committed = 0
        if prepared is not None:
            return self.engine.prefill(tokens, pages, count, start=start, capture=capture, prepared=prepared)
        return self.engine.prefill(tokens, pages, count, start=start, capture=capture, **({"image": image} if image is not None else {}))

    def verify(self, tokens, positions, pages, num_valid, accepted, mode):
        rows, width = tokens.shape
        if mode != ACCEPT_MODE_ARGMAX_IDS or rows != 1 or width != self.engine.width:
            raise ValueError("Compact MTP requires one greedy row at the configured width")
        check_spec_side_tensors(num_valid, accepted, rows, width - 1)
        start = int(positions.reshape(1, -1)[0, 0])
        chosen = torch.zeros_like(tokens, dtype=torch.int32)
        if start >= 0:
            live = 1 + int(num_valid[0])
            if self.engine.pending:
                # The runner may skip proposing when it has no room for another full block.
                self.engine.advance(start - self.engine.length, int(tokens[0, 0]), propose=False)
            decisions = self.engine.observe(start, tokens[0, :live].tolist())
            chosen[0, :live] = torch.tensor(decisions, dtype=torch.int32)
            self.blocks += 1
        return VerifyOutput(spec_mode=mode, argmax_ids=chosen)

    def propose(self, k, tokens, positions, counts, hidden):
        if k + 1 != self.engine.width or tokens.shape[0] != 1:
            raise ValueError("Unexpected compact draft batch")
        proposal = torch.full((1, k), -1, dtype=torch.int32)
        offered = torch.zeros(1, dtype=torch.int32)
        count = int(counts[0])
        if count and int(positions[0, 0]) >= 0:
            pos = int(positions[0, count - 1])
            keep = pos - self.engine.length
            if (not self.engine.pending and keep) or (self.engine.pending and keep != count):
                raise ValueError("Committed token positions do not match the draft state")
            guesses = self.engine.advance(keep, int(tokens[0, count - 1]))
            self.committed += keep
            if guesses:
                proposal[0, :len(guesses)] = torch.tensor(guesses, dtype=torch.int32)
                offered[0] = len(guesses)
        return DraftOutput(draft_token_ids=proposal, num_valid=offered)

class PackedSpeculativeStream:
    """Map scheduler rows onto persistent physical histories for model-owned DSpark.

    The packed block runs in physical order. The runner remaps its logical rows
    as requests end. Only a verified prefix can advance either history.
    """

    def __init__(self, streams, proposals):
        from .compact_draft import ResidentDraft
        from .packed_mtp import PackedMTP
        root = os.getenv("INKLING_DRAFT_CHECKPOINT", "/opt/inkling/draft-checkpoint")
        self.streams = streams
        # The scheduler reserves the largest offer. Peers share a single
        # prediction per row even while the solo lane is enabled.
        solo = proposals if streams.model.pool_global else 1
        parent = 1 if solo > 1 else proposals
        self.engine = PackedMTP(streams.slots, ResidentDraft(streams.model, root, parent), solo_offers=solo)
        self.submitted = []
        self.blocks = self.committed = self.verified_rows = 0

    def begin_prefill(self):
        self.submitted = []

    def prefill_slot(self, model, tokens, pages, count, start=0, *, prepared=None, image=None, global_page_map=None):
        physical = next(i for i, slot in enumerate(self.streams.slots) if slot is model)
        if start == 0:
            if physical in self.submitted:
                raise ValueError("A slot cannot take two new prompts in one submission")
            self.submitted.append(physical)
        elif physical not in self.submitted:
            # A new scheduled step resets submitted. The stream planner checked
            # the first page and target offset, also check the draft after any
            # slot exchanges before accepting the continuation.
            chunk = int(os.getenv("INKLING_SCHEDULED_PREFILL_ROWS", "0"))
            alignment = chunk
            if busy := int(os.getenv("INKLING_BUSY_PREFILL_ROWS", "0")):
                from .prefill_buckets import scheduler_alignment
                alignment = scheduler_alignment(chunk, busy)
            if not chunk or start % alignment or self.engine.draft.lengths[physical] != start:
                raise ValueError("Missing scheduled draft prefill or incorrect draft offset")
            self.submitted.append(physical)
        if prepared is not None:
            return self.engine.prefill_slot(physical, tokens, pages, count, start=start, prepared=prepared)
        options = {"image": image} if image is not None else {}
        if global_page_map is not None:
            options["global_page_map"] = global_page_map
        return self.engine.prefill_slot(physical, tokens, pages, count, start=start, **options)

    def verify(self, tokens, positions, pages, num_valid, accepted, mode, remap=None):
        rows, width = tokens.shape
        engine = self.engine
        if (mode != ACCEPT_MODE_ARGMAX_IDS or width != getattr(engine, "wire_width", engine.width)
                or rows > engine.batch):
            raise ValueError("Unexpected speculative verification shape or mode")
        check_spec_side_tensors(num_valid, accepted, rows, width - 1)
        layout = self.streams.layout
        if remap is not None:
            order = [int(i) for i in remap]
            if sorted(order) != list(range(engine.batch)):
                raise ValueError("Expected a permutation of the complete physical slot map")
            layout = [layout[i] for i in order]
        self.submitted = layout[:rows]
        block = [[] for _ in range(engine.batch)]
        for row, slot in enumerate(self.submitted):
            start = int(positions.reshape(rows, -1)[row, 0])
            if start < 0:
                continue
            if start != engine.draft.lengths[slot]:
                raise ValueError(f"Position {start} does not match slot {slot} at {engine.draft.lengths[slot]}")
            n = 1 + int(num_valid[row])
            block[slot] = tokens[row, :n].tolist()
            if min(block[slot]) < 0:
                raise ValueError("A live verification contains a placeholder token")
        chosen = torch.zeros_like(tokens, dtype=torch.int32)
        if any(block):
            if getattr(engine, "compact_slots", False):
                engine.pack_active(self.streams, layout, block)
                self.submitted = layout[:rows]
            if getattr(engine, "pages", None) is not None:
                # Slot compaction can change where each logical page map belongs.
                maps = [None] * engine.batch
                for row, slot in enumerate(self.submitted):
                    if block[slot]:
                        maps[slot] = pages[row]
                result = engine.observe(block, maps=maps)
            else:
                result = engine.observe(block)
            for row, slot in enumerate(self.submitted):
                n = len(block[slot])
                if n:
                    chosen[row, :n] = torch.tensor(result[slot][:n], dtype=torch.int32)
            self.blocks += 1
            self.verified_rows += sum(bool(ids) for ids in block)
        self.streams.layout = layout
        return VerifyOutput(spec_mode=mode, argmax_ids=chosen)

    def propose(self, k, tokens, positions, counts, hidden):
        engine = self.engine
        rows = tokens.shape[0]
        if k + 1 != getattr(engine, "wire_width", engine.width) or rows > engine.batch:
            raise ValueError("Unexpected packed proposal width")
        proposals = torch.full((rows, k), -1, dtype=torch.int32)
        offered = torch.zeros(rows, dtype=torch.int32)
        keep, anchors = [0] * engine.batch, [0] * engine.batch
        active = []
        for row in range(rows):
            n = int(counts[row])
            if not n or int(positions[row, 0]) < 0:
                continue
            if row >= len(self.submitted) or not 1 <= n <= k + 1:
                raise ValueError("Unexpected live row or accepted count")
            slot = self.submitted[row]
            pos = int(positions[row, n-1])
            expected = engine.draft.lengths[slot] + (n if engine.pending else 0)
            if pos != expected or (not engine.pending and n != 1):
                raise ValueError(f"Committed token position {pos} does not match {expected} in slot {slot}")
            anchors[slot] = int(tokens[row, n-1])
            if engine.pending:
                keep[slot] = n
            active.append((row, slot, max(0, min(k, engine.draft.capacity-pos-1))))
        if active or engine.pending:
            if getattr(engine, "draft_slots", None):
                needed = [False] * engine.batch
                for _row, slot, count in active:
                    needed[slot] = count > 0
                guesses = engine.advance(keep, anchors, active=needed)
            else:
                guesses = engine.advance(keep, anchors)
            self.committed += sum(keep)
            for row, slot, n in active:
                if getattr(engine, "solo", None) is not None:
                    n = min(n, len(guesses[slot]))
                if n:
                    proposals[row, :n] = torch.tensor(guesses[slot][:n], dtype=torch.int32)
                    offered[row] = n
            if self.blocks and self.blocks % 64 == 0 and sum(keep):
                print(f"[packed] {self.blocks} blocks, {self.committed} tokens over "
                      f"{self.verified_rows} verified live rows", flush=True)
        return DraftOutput(draft_token_ids=proposals, num_valid=offered)
