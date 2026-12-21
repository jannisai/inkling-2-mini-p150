# SPDX-License-Identifier: MIT
"""Single-request, host-side proposals from earlier tokens in the same request.

All candidates still pass through the full target verifier. Record only the
committed prefix of a verification, never a rejected token or padding row.
"""


class SuffixIndex:
    def __init__(self, minimum):
        if not 4 <= minimum <= 64:
            raise ValueError("The minimum matching suffix must be between 4 and 64 tokens")
        self.minimum = minimum
        self.history = []
        # Store the most recent end position per 4-gram. Each end links
        # to its predecessor, so a unique phrase costs no separate deque.
        self.locations = {}
        self.previous = [0] * 4

    def extend(self, rows):
        h = self.history
        first = max(4, len(h) + 1)
        h.extend(rows)
        latest = self.locations
        append = self.previous.append
        for end in range(first, len(h) + 1):
            key = (h[end-4], h[end-3], h[end-2], h[end-1])
            append(latest.get(key, 0))
            latest[key] = end

    def predict(self, anchor, width):
        """Find the longest matching suffix including the next target token."""
        h = self.history
        stop = len(h)
        if stop < self.minimum or not width:
            return []
        pos = self.locations.get((h[-3], h[-2], h[-1], anchor))
        if not pos:
            return []
        # For a repeated run the earlier continuation can reach the anchor.
        # Continue the observed period in the proposal only.
        best = self.minimum - 1
        end = None
        # Preserve the 16 newest candidates and newest-first tie breaking.
        for _ in range(16):
            k = 4
            while k < min(pos,64) and h[pos-k-1] == h[stop-k]:
                k += 1
            if k > best:
                best, end = k, pos
                if k == 64:
                    break
            pos = self.previous[pos]
            if not pos:
                break
        if end is None:
            return []
        period = stop + 1 - end
        return [h[i] if i < stop else anchor for i in (end + j % period for j in range(width))]
