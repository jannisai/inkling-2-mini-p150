# SPDX-License-Identifier: MIT
"""Request-local n-gram blocking for the pooled greedy target.

The host describes disallowed continuations of a generated prefix. The
P150 applies them before reducing the complete vocabulary. Verification
rows start from the same committed prefix and include only their own
earlier proposed tokens. Proposals are never themselves treated as facts.
"""
from collections import deque


class RepeatHistory:
    """Track only generated text. No prompt or peer enters the index.

    A long n-gram can occur once and a short one twice. Only the most
    recent 12 distinct blocked extensions fit in a verification row.
    Leave all special tokens in the candidate set, including turn and
    reasoning delimiters. Limit retained history for long generations.
    """

    NORMAL = 199998  # size of the pinned tokenizer before added tokens
    LIMIT = 12
    WINDOW = 8192

    def __init__(self, size=24):
        if not 16 <= size <= 64:
            raise ValueError("Choose a repeat guard between 16 and 64 tokens")
        self.long = size - 1
        self.short = max(7, size // 2 - 1)
        self.reset()

    def reset(self):
        self.text = []
        self.after = {}
        self.last_control = 0

    def _index(self):
        h = self.text
        i = len(h) - 1
        if h[i] >= self.NORMAL:
            self.last_control = i + 1
            return None
        if i - self.last_control < self.short:
            return None
        key = tuple(h[i-self.short:i])
        self.after.setdefault(key, deque(maxlen=32)).append(i)
        return key

    def extend(self, tokens):
        if len(self.text) + len(tokens) > 2 * self.WINDOW:
            kept = self.text[-self.WINDOW-self.long:]
            self.reset()
            self.extend(kept)
        for token in tokens:
            self.text.append(token)
            self._index()

    def preview(self, tokens):
        """Sparse masks for speculative rows. Never mutate the committed state."""
        old = self.text
        boundary = self.last_control
        short = self.short
        long = self.long
        n = len(old)
        if len(tokens) > 8:
            raise ValueError("At most eight verification rows")
        if n + len(tokens) < short:
            return [()] * len(tokens)
        prior = {}
        tail = old[-long:] + list(tokens)
        origin = max(n - long, 0)
        rows = []
        for i, t in enumerate(tokens):
            pos = n + i
            if t >= self.NORMAL:
                boundary = pos + 1
            if pos - boundary >= short:
                preceding = tuple(tail[pos-origin-short:pos-origin])
                prior.setdefault(preceding, []).append(pos)
            end = pos + 1
            if end - boundary < short:
                rows.append(())
                continue
            key = tuple(tail[end-origin-short:end-origin])
            hits = self.after.get(key)
            extra = prior.get(key)
            if not hits and not extra:
                rows.append(())
                continue
            forbidden = []
            seen = set()
            for at in reversed(list(hits or ()) + (extra or [])):
                if end - at > self.WINDOW:
                    break
                word = old[at] if at < n else tokens[at-n]
                if word in forbidden:
                    continue
                # at-short never exceeds n, even for an eight-row verification.
                if (word in seen or
                        (end - boundary >= long and at >= long and
                         old[at-long:at-short] == tail[end-origin-long:end-origin-short])):
                    forbidden.append(word)
                    if len(forbidden) == self.LIMIT:
                        break
                seen.add(word)
            rows.append(tuple(forbidden))
        return rows
