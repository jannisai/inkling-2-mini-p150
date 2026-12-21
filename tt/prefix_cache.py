# SPDX-License-Identifier: MIT
"""Prefix caching for a model that carries state per sequence (the host-side logic; no ttnn in this file).

vLLM's automatic prefix caching reuses KV blocks: when a new prompt starts with tokens whose blocks are still in
the pool, the scheduler hands the request those blocks and asks the model to compute only the rest
(`prefill_forward(..., start_pos=cached)`). For this model the KV blocks are not enough. A decode step also needs
the last three inputs of 192 short convolutions (tt/seqstate.py), and those are not in any block. This module keeps
them: for chosen block boundaries of the sequences it has seen, the convolution states "after n tokens", keyed by
a digest of those n tokens. With the state for a boundary, a cached prefix is served like this:

    restore the states            host -> device copies, no device program
    for each remaining token      one decode step (the captured trace), 39 ms each
    return the last step's logits

and without it the adapter falls back to a full prefill, which is always correct (it rewrites the cached blocks
with the values they already hold).

Where the states come from
  * a full prefill hands over the state at its last block boundary, and at boundaries a missed hit asked for
    (seqstate.Capture: one extra slice per convolution; the prefill's own results do not change);
  * the decode steps of the cached path cross boundaries of the prompt: the state is read at the prompt's last
    boundary (and at boundaries a missed hit asked for);
  * while a sequence is generated, the state is read at every block boundary it crosses (INKLING_PREFIX_DECODE=0
    turns this off: 192 host reads every 64 tokens).

What the scheduler asks: `confirm(token_ids, proposal)` (the plugin's `confirm_prefix_cache_hit`). The answer is
the longest block boundary within the proposal for which a state is kept, or 0 when the cached path would not be
faster than a full prefill (decode steps cost about 39 ms per token, a prefill 13 to 15: a short cached prefix
before a long new part is not worth restoring). A proposal that ends on a boundary without a state is remembered,
so the prefill that follows keeps that boundary and the next request with the same prefix is served.

The engine this talks to (the vLLM adapter in generator_vllm.py, a toy model in tests/test_prefix_cache.py):

    engine.bucket(n)                       -> the prefill length a prompt of n tokens is padded to
    engine.prefill(tokens, n, positions)   -> (logits, {position: states})     full prefill of tokens[0:n]
    engine.step(token, pos)                -> logits                            one decode step
    engine.snapshot()                      -> states
    engine.restore(states)

Correctness does not rest on this file: a wrong decision here costs time, never a wrong token, as long as the
states are complete and a state is only used
with the KV blocks of the same token prefix (the scheduler's block hashes and this file's digest cover the same
tokens).

Environment: INKLING_PREFIX_CACHE=1 (read by the adapter), INKLING_PREFIX_SNAPSHOTS=128 (states kept, 3.8 MB of
host memory each), INKLING_PREFIX_MIN=128 (no state below this many tokens), INKLING_PREFIX_DECODE=1.
"""
import collections
import hashlib
import os
import time

import numpy as np

BLOCK = 64


def as_ints(tokens, n):
    """The first n tokens as a contiguous little-endian int32 array (from a list, a tensor row, an array, or the
    scheduler's read-only token view)."""
    if hasattr(tokens, "detach"):
        tokens = tokens.detach().cpu().numpy()
    if isinstance(tokens, np.ndarray):
        arr = tokens.reshape(-1)[:n]
    else:
        try:
            arr = tokens[:n]
        except TypeError:                                    # a view without slices
            arr = [tokens[i] for i in range(n)]
    arr = np.ascontiguousarray(np.asarray(arr, dtype=np.int64).astype("<i4"))
    if arr.shape[0] != n:
        raise ValueError(f"prefix cache: {arr.shape[0]} tokens where {n} were announced")
    return arr


def prefix_keys(tokens, block=BLOCK):
    """{n: digest of tokens[0:n]} for every block boundary n <= len(tokens). tokens: an int32 array (as_ints)."""
    h = hashlib.blake2b(digest_size=16)
    out = {}
    for n in range(block, len(tokens) + 1, block):
        h.update(tokens[n - block:n].tobytes())
        out[n] = h.copy().digest()
    return out


class Tracker:
    """Which sequence the device state belongs to: how many tokens of it have been processed, and the digest at
    every block boundary passed. `valid` is False whenever that is not known (start-up, warm-up steps, a step at
    an unexpected position); nothing is read from the device then."""

    def __init__(self, block=BLOCK):
        self.block = block
        self.reset()

    def reset(self):
        self.valid, self.n, self.keys = False, 0, {}
        self._h, self._partial = None, []

    def start(self, tokens):
        """The device has just processed exactly tokens[0:len(tokens)] (int32 array)."""
        self.reset()
        self._h = hashlib.blake2b(digest_size=16)
        full = (len(tokens) // self.block) * self.block
        for n in range(self.block, full + 1, self.block):
            self._h.update(tokens[n - self.block:n].tobytes())
            self.keys[n] = self._h.copy().digest()
        self._partial = [int(t) for t in tokens[full:]]
        self.valid, self.n = True, len(tokens)

    def push(self, token, pos):
        """A decode step is about to process `token` at position `pos`. False (and invalid) if that is not the next
        position of the tracked sequence."""
        if not self.valid or pos != self.n:
            self.reset()
            return False
        self._partial.append(int(token))
        self.n += 1
        if len(self._partial) == self.block:
            self._h.update(np.asarray(self._partial, dtype="<i4").tobytes())
            self.keys[self.n] = self._h.copy().digest()
            self._partial = []
        return True

    def key(self, n):
        return self.keys.get(n)


class Costs:
    """Seconds. A full prefill by padded length: the last one the runner asked for, before that an estimate from
    the port's measurements (0.71 s at 32 tokens, 1.6 s at 128, about 6.3 s at 512 and 10.6 s at 768). A decode
    step, a restore and a state read: 39 ms, and placeholders until the first ones are timed."""

    def __init__(self):
        self.prefill = {}
        self.step, self.restore, self.snapshot = 0.039, 0.25, 0.15
        self.frozen = False                               # tests: keep the estimates, ignore what a toy model takes

    def prefill_seconds(self, S):
        return self.prefill.get(S) or 0.41 + 0.0092 * S + 5.3e-6 * S * S

    def measured(self, what, seconds, S=None):
        if self.frozen:
            return
        if what == "prefill":
            self.prefill[S] = seconds
        else:
            setattr(self, what, seconds)


class PrefixCache:
    def __init__(self, block=BLOCK, capacity=None, min_tokens=None, decode_snapshots=None, margin=0.9, log=None):
        env = os.environ.get
        self.block = block
        self.capacity = int(env("INKLING_PREFIX_SNAPSHOTS", "128")) if capacity is None else capacity
        self.min_tokens = int(env("INKLING_PREFIX_MIN", "128")) if min_tokens is None else min_tokens
        self.decode_snapshots = (env("INKLING_PREFIX_DECODE", "1") == "1") if decode_snapshots is None else decode_snapshots
        self.margin = margin                              # the cached path must take less than margin x a full prefill
        self.log = log or (lambda text: print(f"[inkling] prefix cache: {text}", flush=True))
        self.store = collections.OrderedDict()            # digest -> states, least recently used first
        self.wanted = collections.OrderedDict()           # digests of boundaries a proposal ended on without a state
        self.tracker = Tracker(block)
        self.costs = Costs()
        self.stats = collections.Counter()
        self.enabled = True
        self._prompt_n = 0                                # length of the tracked sequence's prompt

    # ---- bookkeeping ------------------------------------------------------------------------------------------
    def disable(self, why):
        """Stop using and collecting states (a device copy failed). Every later prefill is a full one."""
        if self.enabled:
            self.enabled = False
            self.store.clear()
            self.wanted.clear()
            self.tracker.reset()
            self.log(f"switched off: {why}. Every prefill is a full one from here on.")

    def _put(self, key, states):
        self.store[key] = states
        self.store.move_to_end(key)
        self.wanted.pop(key, None)
        while len(self.store) > self.capacity:
            self.store.popitem(last=False)
            self.stats["evicted"] += 1
        self.stats["states stored"] += 1

    def _want(self, key):
        self.wanted[key] = True
        self.wanted.move_to_end(key)
        while len(self.wanted) > 64:
            self.wanted.popitem(last=False)

    def _floor(self, n):
        return (n // self.block) * self.block

    # ---- the scheduler's question -----------------------------------------------------------------------------
    def confirm(self, token_ids, proposal, bucket_of):
        """How many of the `proposal` cached tokens will be served from kept states (0: none; else a block
        boundary <= proposal). token_ids: the request's tokens; bucket_of(n): the padded prefill length for n."""
        if not self.enabled:
            return 0
        n = len(token_ids)
        p = self._floor(min(int(proposal), n - 1))
        self.stats["proposals"] += 1
        if p < self.block:
            return 0
        keys = prefix_keys(as_ints(token_ids, p), self.block)
        tr = self.tracker                                 # the sequence on the device: if it stopped on a boundary of
        on_device = tr.n if tr.valid and tr.n % self.block == 0 and tr.n >= max(self.block, self.min_tokens) else 0
        kept = lambda b: keys[b] in self.store or (b == on_device and tr.key(b) == keys[b])   # noqa: E731  this prompt, the
        best = next((b for b in range(p, 0, -self.block) if kept(b)), 0)                    # next prefill reads that state first
        if best < p and p >= self.min_tokens:
            self._want(keys[p])                           # the prefill that follows keeps this boundary
        if best == 0:
            self.stats["proposals without a state"] += 1
            return 0
        if not self._worth(n, best, bucket_of):
            self.stats["proposals not worth restoring"] += 1
            return 0
        self.stats["proposals confirmed"] += 1
        return best

    def _worth(self, n, cached, bucket_of):
        """Is restoring and decoding tokens cached..n-1 faster than a full prefill of n tokens (by the margin)?"""
        try:
            full = self.costs.prefill_seconds(bucket_of(n))
        except Exception:  # noqa: BLE001  (a prompt beyond the largest bucket: the runner will reject it)
            return False
        return (n - cached) * self.costs.step + self.costs.restore < self.margin * full

    # ---- the model's side -------------------------------------------------------------------------------------
    def _read_state(self, engine, key):
        t0 = time.time()
        try:
            states = engine.snapshot()
        except Exception as e:  # noqa: BLE001
            self.disable(f"reading the states failed ({type(e).__name__}: {str(e)[:120]})")
            return
        self.costs.measured("snapshot", time.time() - t0)
        self._put(key, states)

    def _at_boundary(self, engine, phase, last=None):
        """Called before a step and before a prefill: if the tracked sequence stands on a block boundary whose
        state is worth keeping and is not kept yet, read it. phase: "prompt" (decode steps over a prompt: only its
        last boundary and boundaries a missed hit asked for), "decode" (generation: every boundary, if enabled),
        "end" (the sequence is about to be replaced: the boundary it stopped on)."""
        tr = self.tracker
        if not (self.enabled and tr.valid) or tr.n % self.block or tr.n < max(self.block, self.min_tokens):
            return
        key = tr.key(tr.n)
        if key is None or key in self.store:
            return
        if phase == "prompt" and tr.n != last and key not in self.wanted:
            return
        if phase == "decode" and not self.decode_snapshots and key not in self.wanted:
            return
        self._read_state(engine, key)

    def before_decode_step(self, engine, token, pos):
        """The runner is about to decode `token` at `pos` (generation)."""
        tr = self.tracker
        if tr.valid and pos == tr.n:
            # a prompt that ends on a boundary: its state is the one the next turn's hit will end on
            self._at_boundary(engine, "prompt" if tr.n == self._prompt_n else "decode", self._prompt_n)
            tr.push(token, pos)
        else:
            tr.reset()                                    # not the tracked sequence: a warm-up step, or unknown history

    def prefill(self, engine, tokens, start, n, timed=True):
        """One prefill row: tokens[0:n] is the sequence so far and the scheduler says the first `start` tokens are
        in the KV cache. Returns the logits after token n-1."""
        toks = as_ints(tokens, n)
        keys = prefix_keys(toks, self.block)
        self._at_boundary(engine, "end")                  # the previous sequence's state, before it is overwritten
        self.tracker.reset()                              # from here until this prefill has succeeded, the device
        states = None                                     # state belongs to no known sequence
        if self.enabled and start > 0:
            if start % self.block == 0 and start < n:
                states = self.store.get(keys[start])      # (self.enabled again: reading the last state may have failed)
            if states is None:
                self.stats["fallbacks"] += 1
                self.log(f"the scheduler reused {start} of {n} tokens, but no state is kept for that prefix: full prefill")
            elif not self._worth(n, start, engine.bucket):    # only without the confirm hook: confirm declines these
                states = None
                self.stats["hits not worth restoring"] += 1
                self.log(f"the scheduler reused {start} of {n} tokens; {n - start} decode steps would take longer than a full prefill")
        if states is not None:
            self.store.move_to_end(keys[start])
            return self._continue(engine, toks, keys, start, n, states)
        return self._full(engine, toks, keys, n, timed)

    def _full(self, engine, toks, keys, n, timed):
        positions = []
        if self.enabled:
            last = self._floor(n)
            usable = [b for b in keys if b >= self.min_tokens and keys[b] not in self.store]
            asked = sorted(b for b in usable if keys[b] in self.wanted)[-3:]
            positions = sorted(set(asked) | ({last} if last in usable else set()))
        t0 = time.time()
        try:
            logits, captured = engine.prefill(toks, n, positions)
        except Exception as e:  # noqa: BLE001
            if not positions:
                raise
            self.disable(f"a prefill that also kept states failed ({type(e).__name__}: {str(e)[:120]})")
            logits, captured = engine.prefill(toks, n, [])
            timed = False
        seconds = time.time() - t0
        if timed:
            self.costs.measured("prefill", seconds, engine.bucket(n))
        for b, states in captured.items():
            self._put(keys[b], states)
        self.tracker.start(toks)
        self._prompt_n = n
        self.stats["full prefills"] += 1
        if self.enabled:
            self.log(f"full prefill of {n} tokens in {seconds:.2f} s" +
                     (f", states kept at {sorted(captured)}" if captured else ""))
        return logits

    def _continue(self, engine, toks, keys, start, n, states):
        t0 = time.time()
        try:
            engine.restore(states)
        except Exception as e:  # noqa: BLE001
            self.disable(f"restoring the states failed ({type(e).__name__}: {str(e)[:120]})")
            return self._full(engine, toks, keys, n, timed=False)     # rewrites every state and every block
        t1 = time.time()
        self.tracker.start(toks[:start])
        last, logits, reads = self._floor(n), None, self.stats["states stored"]
        snapshot_seconds = 0.0
        try:
            for p in range(start, n):
                t = time.time()
                self._at_boundary(engine, "prompt", last)
                snapshot_seconds += time.time() - t
                self.tracker.push(int(toks[p]), p)
                logits = engine.step(int(toks[p]), p)
        except BaseException:
            self.tracker.reset()                          # a step that failed leaves a state no digest describes
            raise
        t2 = time.time()
        self._prompt_n = n
        self.costs.measured("restore", t1 - t0)
        self.costs.measured("step", (t2 - t1 - snapshot_seconds) / (n - start))
        self.stats["cached prefills"] += 1
        self.stats["tokens from the cache"] += start
        self.stats["tokens by decode steps"] += n - start
        try:
            full = f"{self.costs.prefill_seconds(engine.bucket(n)):.1f} s"
        except Exception:  # noqa: BLE001
            full = "unknown"
        n_reads = self.stats["states stored"] - reads
        read_text = f", {n_reads} state read(s) {snapshot_seconds:.2f} s" if n_reads else ""
        self.log(f"{start} of {n} tokens from the cache; {n - start} decode steps in {t2 - t1:.2f} s, restore {t1 - t0:.2f} s"
                 f"{read_text} (a full prefill of this length: about {full})")
        return logits

    def summary(self):
        kept = len(self.store)
        return (f"{kept} states kept, " + ", ".join(f"{k} {v}" for k, v in sorted(self.stats.items())))
