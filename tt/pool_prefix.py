# SPDX-License-Identifier: MIT
"""One model-owned prompt checkpoint for a trusted, text-only pooled MTP server.

Restore only at an actual chunk boundary. The scheduler continues to reserve
private pages for every request, including all hits. The next nonempty chunk
produces the serving logits and replaces the draft anchor. Nothing aliases the
previous request's writable pages. This is independent of vLLM block sharing.
"""
from dataclasses import dataclass
import os

import torch


@dataclass(frozen=True)
class Plan:
    reuse: int = 0
    save: int = 0


def plan(tokens, saved, chunk, capacity):
    """Longest complete chunk prefix with a live suffix, or a new snapshot."""
    n = len(tokens)
    if n <= chunk:
        return Plan()
    cut = min(capacity, (n-1)//chunk * chunk)
    if saved is not None and len(saved) <= cut and torch.equal(tokens[:len(saved)], saved):
        return Plan(len(saved), cut if cut > len(saved) else 0)
    return Plan(0, cut)


def capacity_for(value, *, chunk, context, pooled, packed, scheduled, images):
    if value == 0:
        return 0
    if (not pooled or not packed or scheduled or images or chunk != 4096 or
            value < chunk or value % chunk or value > 131072 or value >= context):
        raise ValueError("INKLING_POOL_PREFIX_ROWS needs text-only pooled MTP with whole requests, "
                         "4096-row chunks and a multiple of 4096 below context, up to 131072")
    return value


def physical_pages(table, blocks):
    """The zero page and MTP rollback pages are never scheduler-owned."""
    pages = table.reshape(-1).tolist()
    if (not pages or len(pages) != len(set(pages)) or min(pages) < 0 or max(pages) >= blocks):
        raise ValueError("Expected distinct live scheduler pages")
    return pages


def private_state(slot):
    from . import seqstate
    # Preserve all representations of each convolution. A continuation may
    # consume a different form from the packed decode checkpoint.
    values = [t for layer in slot.layers if layer.is_sliding
              for visit in layer.passes for t in visit.attn.kv_cache]
    for conv in seqstate.convs(slot):
        values.extend([conv.state, getattr(getattr(conv, "head", None), "state", None)])
    by_address = {v.buffer_address(): v for v in values if v is not None}
    return list(by_address.values())


class PoolPrefix:
    def __init__(self, spec, capacity, chunk=4096):
        from .kernels.prefix_tiles import PrefixTiles, storage_like
        self.spec = spec
        self.chunk = chunk
        self.capacity = capacity
        self.key = None
        self.progress = os.getenv("INKLING_CONTEXT_PROGRESS") == "1"
        self.hits = self.saves = self.tokens = 0
        e = spec.engine
        self.block = e.model.block_size
        if self.block != 64 or e.batch != 16 or not e.model.pool_global:
            raise ValueError("Expected 16 slots with pooled 64-token blocks")
        main = [t for layer in e.model.layers if not layer.is_sliding
                for visit in layer.passes for t in visit.attn.kv_cache]
        draft = [t for group in (e.draft.kv, e.draft.prefix_kv or ())
                 for pair in group for t in pair]
        self.tiles = PrefixTiles(main, draft, blocks=e.model.max_num_blocks,
                                 capacity=capacity//self.block, slots=e.batch)
        self.local = [private_state(slot) for slot in e.slots]
        first = self.local[0]
        def signature(xs):
            return [(tuple(x.shape), x.dtype, x.layout) for x in xs]
        if any(signature(xs) != signature(first) for xs in self.local[1:]):
            raise ValueError("Incompatible private histories")
        addresses = [t.buffer_address() for row in self.local for t in row]
        if len(addresses) != len(set(addresses)):
            raise ValueError("Cannot snapshot aliased private slot state")
        self.frozen = [storage_like(t) for t in first]
        # Compile both copy programs before any trace reserves temporary
        # addresses. Their direction and page count are runtime arguments.
        # Save only into scratch. A None key makes these contents unusable.
        self._transfer(0, [0], restore=False)
        size = sum(t.buffer_num_pages()*t.buffer_page_size() for t in self.frozen+self.tiles.arrays[1::2])
        print(f"[inkling] pooled prefix capacity={capacity} rows, storage={size} bytes. "
              "Exact token matches may reuse computation across clients.", flush=True)

    def _transfer(self, slot, pages, *, restore):
        from .kernels import page_swap
        if self.spec.engine.pending:
            raise ValueError("Cannot move a prefix during target verification")
        self.tiles.transfer(pages, slot, restore=restore)
        source, dest = self.local[slot], self.frozen
        if restore:
            source, dest = dest, source
        page_swap.swap(zip(source, dest, strict=True), copy_only=True)

    def begin(self, model, tokens, table):
        """Restore at most one prefix. Return the skipped rows and a possible save point."""
        e = self.spec.engine
        slot = next(i for i, other in enumerate(e.slots) if model is other)
        ids = torch.as_tensor(tokens, dtype=torch.int32).reshape(-1)
        if len(ids) <= self.chunk:
            return Plan()
        if table.numel() != (len(ids) + self.block-1)//self.block:
            raise ValueError("Expected one page per live prompt block")
        pages = physical_pages(table, e.model.max_num_blocks)
        action = plan(ids, self.key, self.chunk, self.capacity)
        skip = action.reuse
        if skip:
            if slot in self.spec.submitted:
                raise ValueError("Duplicate prompt for one physical slot")
            self._transfer(slot, pages[:skip//self.block], restore=True)
            # The suffix's first prefill overwrites this slot's draft.last
            # before any proposal reads it. The three context layers need
            # only their own K/V rings. No peer's anchor row is overwritten.
            e.draft.lengths[slot] = skip
            if e.match:
                from .verified_suffix import SuffixIndex
                index = SuffixIndex(e.match)
                index.extend(ids[:skip].tolist())
                e.matches[slot] = index
            self.spec.submitted.append(slot)
            self.hits += 1
            self.tokens += skip
            if self.progress:
                print(f"[inkling] prefix hit rows={skip} prompt={len(ids)} slot={slot} "
                      f"hits={self.hits} saved_tokens={self.tokens}", flush=True)
        return action

    def capture(self, model, tokens, table, cut):
        e = self.spec.engine
        slot = next(i for i, other in enumerate(e.slots) if model is other)
        if (cut <= 0 or cut > self.capacity or cut % self.chunk or
                len(tokens) <= cut or e.draft.lengths[slot] != cut or slot not in self.spec.submitted):
            raise ValueError("Only a confirmed non-final prompt boundary can be saved")
        pages = physical_pages(table[:cut//self.block], e.model.max_num_blocks)
        # Invalidate the old key before issuing the first overwriting copy.
        # Future operations run in FIFO order on the same command queue.
        self.key = None
        self._transfer(slot, pages, restore=False)
        self.key = torch.as_tensor(tokens[:cut], dtype=torch.int32).reshape(-1).clone()
        self.saves += 1
        if self.progress:
            print(f"[inkling] prefix stored rows={cut} slot={slot} saves={self.saves}", flush=True)
