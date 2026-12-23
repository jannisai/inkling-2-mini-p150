# SPDX-License-Identifier: MIT
"""Request-local repetition control for the pooled greedy target.

Remember continuations separately for normal text, thought and tool calls.
A single ordinary reuse of a phrase should be cheap. If long runs reappear across
a substantial part of a recent block, constrain shorter phrases until it subsides.
Only generated tokens participate. There is no stop rule or EOS bonus.
"""


class AdaptiveHistory:
    NORMAL = 199998
    TEXT = 200004
    KINDS = frozenset((TEXT, 200008, 200049, 200057))
    WINDOW = 8192
    SPAN = 128
    HOLD = 128
    LIMIT = 12
    LOOKBACK = 32

    # Inkling 2 Mini byte-level vocabulary. Reuse of punctuation and entire
    # lines is routine inside a code block or a series of JSON records.
    BEGIN, PLAIN, FENCE, DATA = range(4)
    TICKS = (68790, 158841)                 # three backticks, with/without space
    OPEN = (58, 90, 196983, 196989)         # [ or {, with/without space
    BLANK = (197, 198, 220, 68014, 149859, 197045)
    TOOLS = (200049, 200057)

    def __init__(self, size=64):
        if not 16 <= size <= 64:
            raise ValueError("Choose a repeat guard between 16 and 64 tokens")
        self.order = size
        self.reset()

    def reset(self):
        self.text = []
        self.after = {}
        self.mass = [0]
        self.brief = [0]
        self.until = 0
        self.base_kind = self.kind = self.TEXT
        self.boundary = 0
        self.styles = [self.BEGIN]
        self.last_data = 0

    def _style(self, token):
        if token >= self.NORMAL:
            return self.BEGIN
        prev = self.styles[-1]
        if self.kind in self.TOOLS or prev == self.DATA:
            return self.DATA
        if token in self.TICKS:
            return self.PLAIN if prev == self.FENCE else self.FENCE
        if prev == self.BEGIN:
            if token in self.OPEN:
                return self.DATA
            return self.BEGIN if token in self.BLANK else self.PLAIN
        return prev

    def _append(self, token):
        """Index three-token prefixes. Measure four- and eight-token reuse."""
        h = self.text
        i = len(h)
        key = None
        four = eight = False
        if token >= self.NORMAL:
            self.boundary = i + 1
            self.until = 0
            if token in self.KINDS:
                self.kind = token
        elif i - self.boundary >= 3:
            key = (self.kind, *h[-3:])
            positions = self.after.setdefault(key, [])
            if positions:
                # The last three inputs already match. Check the continuation,
                # then check the first four inputs for the longer pattern.
                start = h[-7:-3] if i - self.boundary >= 7 else None
                for j in reversed(positions[-self.LOOKBACK:]):
                    if i - j > self.WINDOW:
                        break
                    if h[j] == token:
                        four = True
                        if start is None:
                            break
                        if j >= 7 and h[j-7:j-3] == start:
                            eight = True
                            break
            positions.append(i)
        style = self._style(token)
        if style in (self.FENCE, self.DATA):
            if self.styles[-1] != style:
                self.until = 0
            self.last_data = i + 1
        self.styles.append(style)
        h.append(token)
        self.brief.append(self.brief[-1] + four)
        self.mass.append(self.mass[-1] + eight)
        if eight:
            begin = max(self.boundary, i + 1 - self.SPAN)
            # Require a full window of duplicated eight-grams if that
            # window includes structured output. Count across fences too,
            # so loops containing entire code blocks are still detectable.
            threshold = self.SPAN if self.last_data > begin else self.order
            if self.mass[-1] - self.mass[begin] >= threshold:
                self.until = i + 1 + self.HOLD
        return key

    def extend(self, tokens):
        if len(self.text) + len(tokens) > 2 * self.WINDOW:
            cut = len(self.text) - self.WINDOW - self.SPAN - self.HOLD - 64
            # Rebuild enough context to recover every eight-token match
            # contributing to the current pressure and every valid suffix.
            saved = self.text[cut:]
            kind = next((t for t in reversed(self.text[:cut]) if t in self.KINDS), self.base_kind)
            style = self.styles[cut]
            self.reset()
            self.styles[0] = style
            self.base_kind = self.kind = kind
            for token in saved:
                self._append(token)
        for token in tokens:
            self._append(token)

    def _mask(self):
        h = self.text
        n = len(h)
        active = n - self.boundary
        if n > self.until or active < 3:
            return ()
        prev = self.after.get((self.kind, *h[-3:]))
        if not prev:
            return ()
        # Trigger on longer phrases but look for shorter, persistent
        # patterns during recovery. Ordinary text bypasses this path.
        recent = self.brief[n] - self.brief[max(n - self.SPAN, self.boundary)]
        if recent >= 64:
            long, short = 3, 3
        elif recent >= 40:
            long, short = 4, 3
        else:
            long, short = 6, 4
        if active < short:
            return ()
        found = set()
        blocked = []
        prefix = h[-short:-3]
        for j in reversed(prev[-self.LOOKBACK:]):
            if n-j > self.WINDOW or j < short:
                break
            word = h[j]
            if word in blocked or h[j-short:j-3] != prefix:
                continue
            if (word in found or
                    (active >= long and j >= long and h[j-long:j-short] == h[-long:-short])):
                blocked.append(word)
                if len(blocked) == self.LIMIT:
                    break
            found.add(word)
        return tuple(blocked)

    def preview(self, tokens):
        """Return one mask per row, discarding provisional state on exit."""
        if len(tokens) > 8:
            raise ValueError("At most eight verification rows")
        count = len(self.text)
        kind, start, until = self.kind, self.boundary, self.until
        data = self.last_data
        undo, rows = [], []
        try:
            for t in tokens:
                undo.append(self._append(t))
                rows.append(self._mask())
        finally:
            for key in reversed(undo):
                if key is not None:
                    entries = self.after[key]
                    entries.pop()
                    if not entries:
                        del self.after[key]
            del self.brief[count+1:]
            del self.mass[count+1:]
            del self.text[count:]
            del self.styles[count+1:]
            self.last_data = data
            self.kind, self.boundary, self.until = kind, start, until
        return rows
