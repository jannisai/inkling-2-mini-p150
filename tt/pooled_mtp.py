# SPDX-License-Identifier: MIT
"""Per-slot bindings for speculative blocks in a scheduler-owned global KV pool."""
import torch


class VerifyPages:
    """Stable device tables for verification, including uncommitted padding.

    The scheduler owns [0, pool). Page pool is the permanent zero page of
    prefill. Each physical slot has another page beyond it for dummy writes.
    A table covers both rows of one verification. Only the pages covering
    submitted inputs may point into the scheduler's arena.
    """

    def __init__(self, batch, pool, limit, block):
        if block != 64 or limit % block or pool < limit // block:
            raise ValueError("Unexpected pooled verification layout")
        self.pool = pool
        self.block = block
        self.limit = limit
        # A final anchor may be padded beyond the logical context. Include
        # that entry and the aligned line that the attention reader fetches.
        self.entries = ((limit // block + 1 + 15) // 16) * 16
        self.tables = torch.empty((batch, self.entries), dtype=torch.int32)
        for i, table in enumerate(self.tables):
            table.fill_(self.scratch(i))
        self.counts = [0] * batch

    def scratch(self, slot):
        return self.pool + 1 + slot

    def update(self, positions, live, maps):
        if not len(positions) == len(live) == len(maps) == len(self.counts):
            raise ValueError("Expected physical slots for every map")
        changes = {}
        for slot, (start, n, pages) in enumerate(zip(positions, live, maps)):
            if not 0 <= start <= start+n <= self.limit:
                raise ValueError("Live block outside the target context")
            used = (start + n + self.block - 1) // self.block if n else 0
            if used:
                if pages is None or pages.numel() < used:
                    raise ValueError("Live verification has no scheduler page")
                ids = pages.reshape(-1)[:used]
            else:
                ids = self.tables[slot, :0]
            if self.counts[slot] == used and (not used or torch.equal(self.tables[slot, :used], ids)):
                continue
            if used and (int(ids.min()) < 0 or int(ids.max()) >= self.pool):
                raise ValueError("Scheduler page outside the global KV pool")
            changes[slot] = ids
        if changes:
            # Prefix caching is disabled. Silent aliasing would let one
            # request overwrite another's committed KV. Check before upload.
            bound = torch.cat([changes[i] if i in changes else self.tables[i, :n]
                               for i, n in enumerate(self.counts)])
            if bound.numel() != torch.unique(bound).numel():
                raise ValueError("Aliased scheduler pages across verification rows")
        for slot, ids in changes.items():
            n = ids.numel()
            self.tables[slot, :n].copy_(ids)
            self.tables[slot, n:self.counts[slot]].fill_(self.scratch(slot))
            self.counts[slot] = n
        return list(changes)
