"""Host test of tt/prefix_cache.py with a toy model and a toy scheduler (no card, no ttnn, no vLLM).

The toy model has what matters about the real one: a paged KV pool addressed through a page table, a state per
sequence that is not in the pool (the last three tokens, like the last three inputs of a short convolution), a
prefill over a whole prompt and a decode step. Its "logits" are a digest of everything a step may read: the KV
entries of positions 0..pos through the page table and the state before the step. So a stale state, a missing
state or a KV block that belongs to other tokens changes the next token, and the generated text diverges.

The toy scheduler does what vLLM's prefix caching does: full blocks are registered under a hash of all tokens up
to their end, a new prompt takes the longest run of registered blocks (at most n - 1 tokens), the model is asked
to confirm, freed blocks stay registered until the pool hands them out again (the tail of a request first).

Every scenario is run twice: through the prefix cache, and on a fresh model without any caching. The outputs
(first-token logits and every generated token) must be equal, and the counters must show that the cached run did
what the scenario is about (a hit, a fallback, a refusal). The last part breaks the cache on purpose: the same
scenarios with a state that is restored wrongly must fail the comparison.

Run: python3 tests/test_prefix_cache.py   (from the repo root)"""
import hashlib
import importlib.util
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("prefix_cache", os.path.join(HERE, "..", "tt", "prefix_cache.py"))
prefix_cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prefix_cache)

BLOCK, VOCAB = 64, 5000
BUCKETS = (32, 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048)


class ToyModel:
    """KV pool + per-sequence state + page table. counters: what the device would have been asked to do."""

    def __init__(self, break_restore=False):
        self.kv, self.state, self.page_table = {}, (None, None, None), []
        self.count = {"prefill tokens": 0, "steps": 0, "snapshots": 0, "restores": 0, "captures": 0}
        self.break_restore = break_restore

    def _logits(self, pos, state_before):
        h = hashlib.sha256()
        for t in range(pos + 1):
            h.update(repr(self.kv[(self.page_table[t // BLOCK], t % BLOCK)]).encode())      # KeyError: a block never written
        h.update(repr(state_before).encode())
        return h.digest()

    # ---- the engine interface of tt/prefix_cache.py ----
    def bucket(self, n):
        return next(b for b in BUCKETS if b >= n)

    def prefill(self, tokens, n, positions):
        toks = [int(t) for t in tokens[:n]]
        at = lambda p: tuple(toks[p - 1 - j] if p - 1 - j >= 0 else None for j in range(3))   # noqa: E731  state after p tokens
        for t, tok in enumerate(toks):                    # what a position leaves in the pool depends on the state it saw
            self.kv[(self.page_table[t // BLOCK], t % BLOCK)] = (tok, t, at(t))
        self.state = at(n)
        self.count["prefill tokens"] += n
        self.count["captures"] += len(positions)
        return self._logits(n - 1, at(n - 1)), {p: at(p) for p in positions}

    def step(self, token, pos):
        self.kv[(self.page_table[pos // BLOCK], pos % BLOCK)] = (int(token), pos, self.state)
        logits = self._logits(pos, self.state)
        self.state = (int(token), self.state[0], self.state[1])
        self.count["steps"] += 1
        return logits

    def snapshot(self):
        self.count["snapshots"] += 1
        return tuple(self.state)

    def restore(self, states):
        self.count["restores"] += 1
        self.state = (states[1], states[0], states[2]) if self.break_restore else tuple(states)


def next_token(logits):
    return int.from_bytes(logits[:4], "little") % VOCAB


class CacheDriver:
    """What the scheduler below talks to: a toy model, through a PrefixCache or without one."""

    def __init__(self, model, cache):
        self.model, self.cache = model, cache

    def confirm(self, prompt, proposal):
        return 0 if self.cache is None else self.cache.confirm(prompt, proposal, self.model.bucket)

    def prefill(self, prompt, cached, blocks):
        self.model.page_table = blocks
        if self.cache is None:
            return self.model.prefill(prompt, len(prompt), [])[0]
        return self.cache.prefill(self.model, prompt, cached, len(prompt))

    def step(self, token, pos, blocks):
        self.model.page_table = blocks
        if self.cache is not None:
            self.cache.before_decode_step(self.model, token, pos)
        return self.model.step(token, pos)

    sample = staticmethod(next_token)


class ToyScheduler:
    """Block pool with vLLM's prefix caching rules. driver: confirm(prompt, proposal) -> cached tokens,
    prefill(prompt, cached, blocks) -> logits, step(token, pos, blocks) -> logits, sample(logits) -> token.
    This test drives the scheduler without a vLLM server."""

    def __init__(self, driver, n_blocks=40):
        self.driver = driver
        self.free = list(range(n_blocks))                 # head: handed out next
        self.by_hash, self.hash_of = {}, {}
        self.log = []

    @staticmethod
    def chain(tokens):
        h, out = hashlib.sha1(), []
        for b in range(len(tokens) // BLOCK):
            h.update(repr(tokens[b * BLOCK:(b + 1) * BLOCK]).encode())
            out.append(h.copy().hexdigest())
        return out

    def _take(self):
        blk = self.free.pop(0)
        old = self.hash_of.pop(blk, None)                 # handed out again: no longer a cached block
        if old is not None and self.by_hash.get(old) == blk:
            del self.by_hash[old]
        return blk

    def run(self, prompt, n_new, ask=True):
        """One request. Returns (first logits, generated tokens, cached tokens used). ask=False: a scheduler
        without the confirm hook, which reuses every registered block."""
        n = len(prompt)
        hashes = self.chain(prompt)[: (n - 1) // BLOCK]   # a hit covers at most n - 1 tokens
        hit = []
        for h in hashes:
            if h not in self.by_hash:
                break
            hit.append(self.by_hash[h])
        proposal = len(hit) * BLOCK
        cached = proposal
        if proposal and ask:
            cached = self.driver.confirm(prompt, proposal)
            assert 0 <= cached <= proposal and cached % BLOCK == 0
            assert self.driver.confirm(prompt, proposal) == cached, "confirm must be repeatable"
        hit = hit[: cached // BLOCK]
        for blk in hit:
            self.free.remove(blk)                         # in use again (they keep their hash)
        blocks = hit + [self._take() for _ in range(-(-n // BLOCK) - len(hit))]
        logits = self.driver.prefill(prompt, cached, blocks)
        first, seq, generated = logits, list(prompt), []
        for i in range(n_new):
            tok = self.driver.sample(logits)
            generated.append(tok)
            if i == n_new - 1:
                break                                     # the last sampled token is never fed back
            pos = len(seq)
            if pos // BLOCK == len(blocks):
                blocks.append(self._take())
            logits = self.driver.step(tok, pos, blocks)
            seq.append(tok)
        for b, h in enumerate(self.chain(seq)):           # full, computed blocks become cached blocks
            if h not in self.by_hash:
                self.by_hash[h], self.hash_of[blocks[b]] = blocks[b], h
        self.free.extend(reversed(blocks))                # the tail is handed out first
        self.log.append((n, cached))
        return first, generated, cached


def reference(prompt, n_new):
    return ToyScheduler(CacheDriver(ToyModel(), None)).run(prompt, n_new)[:2]


def make_cache(**kw):
    lines = []
    args = dict(block=BLOCK, capacity=64, min_tokens=128, decode_snapshots=True, log=lines.append)
    args.update(kw)
    cache = prefix_cache.PrefixCache(**args)
    cache.lines = lines
    cache.costs.frozen = True                             # decide with the port's estimates, not with the toy's timings
    return cache


def check(name, sched, prompt, n_new, expect_cached=None):
    got = sched.run(prompt, n_new)
    want = reference(prompt, n_new)
    assert got[0] == want[0], f"{name}: the first token's logits differ from a run without the cache"
    assert got[1] == want[1], f"{name}: generated tokens differ from a run without the cache (first at {next(i for i, (a, b) in enumerate(zip(got[1], want[1])) if a != b)})"
    if expect_cached is not None:
        assert got[2] == expect_cached, f"{name}: {got[2]} tokens served from the cache, expected {expect_cached}"
    return got


def scenarios(break_restore=False):
    rng = random.Random(0)
    toks = lambda n: [rng.randrange(VOCAB) for _ in range(n)]  # noqa: E731
    out = []

    # 1. a conversation: each turn's prompt is the previous prompt, the previous answer and something new
    model, cache = ToyModel(break_restore), make_cache()
    s = ToyScheduler(CacheDriver(model, cache))
    p1 = toks(300)
    f, g1, c = check("turn 1", s, p1, 100, 0)
    assert model.count["captures"] == 1 and len(cache.store) >= 2, "turn 1 keeps the prompt's last boundary and the boundaries it generates over"
    p2 = p1 + g1[:-1] + toks(50)                                   # 300 + 99 + 50 = 449 tokens
    before = dict(model.count)
    f, g2, c = check("turn 2 (prompt + answer + new)", s, p2, 80, 384)
    assert model.count["prefill tokens"] == before["prefill tokens"], "turn 2 must not run a prefill"
    assert model.count["steps"] - before["steps"] == (449 - 384) + 79
    assert model.count["restores"] - before["restores"] == 1
    out.append(("conversation, answer kept in the prompt", f"384 of 449 tokens from the cache, {449 - 384} decode steps"))

    # 2. the answer is not in the next prompt (reasoning dropped): the hit ends at the first prompt's last boundary
    p3 = p1 + toks(40)                                             # 340 tokens, shares 300 with turn 1
    before = dict(model.count)
    f, g3, c = check("turn 3 (prompt + other continuation)", s, p3, 40, 256)
    assert model.count["prefill tokens"] == before["prefill tokens"]
    out.append(("answer not in the next prompt", "256 of 340 tokens from the cache (the state a full prefill kept at its last boundary)"))
    # ... and with 120 new tokens instead of 40 the 164 decode steps would take longer than the prefill: declined
    check("turn 3 with a longer new part", s, p1 + toks(120), 5, 0)

    # 3. a new conversation with the same system prompt: the first one misses and asks, the second one hits
    model, cache = ToyModel(break_restore), make_cache()
    s = ToyScheduler(CacheDriver(model, cache))
    system = toks(220)                                             # shared: boundary 192
    check("conversation A", s, system + toks(150), 30, 0)          # keeps its last boundary 320, not 192
    before = dict(model.count)
    check("conversation B (same system prompt)", s, system + toks(170), 30, 0)
    # (every proposal is asked twice by this scheduler, as the plugin may ask several times: counts come in pairs)
    assert cache.stats["proposals without a state"] == 2 and model.count["captures"] - before["captures"] == 2, \
        "B's prefill keeps its own last boundary and the boundary the missed hit ended on"
    before = dict(model.count)
    f, g, c = check("conversation C (same system prompt)", s, system + toks(60), 30, 192)
    assert model.count["prefill tokens"] == before["prefill tokens"] and model.count["steps"] - before["steps"] == (280 - 192) + 29
    out.append(("shared system prompt", "the second conversation misses and keeps the boundary, the third is served from it"))

    # 4. a long new part after a short cached prefix: not worth restoring
    model, cache = ToyModel(break_restore), make_cache()
    s = ToyScheduler(CacheDriver(model, cache))
    base = toks(200)
    check("base", s, base, 10, 0)
    check("base again, to have a state at 192", s, base + toks(10), 10)       # the miss asks for 192 ...
    check("base once more", s, base + toks(12), 10, 192)                      # ... and this one is served
    before = dict(cache.stats)
    check("short prefix, long new part", s, base + toks(1200), 10, 0)
    assert cache.stats["proposals not worth restoring"] - before.get("proposals not worth restoring", 0) == 2
    before = dict(model.count)                                     # and a scheduler that does not ask gets a full prefill
    prompt = base + toks(1100)
    f, g, c = s.run(prompt, 4, ask=False)
    assert c == 192 and (f, g) == reference(prompt, 4) and cache.stats["hits not worth restoring"] == 1
    assert model.count["prefill tokens"] - before["prefill tokens"] == len(prompt) and model.count["restores"] == before["restores"]
    out.append(("192 cached tokens before 1,200 new ones", "declined: 1,208 decode steps would take longer than the prefill"))

    # 5. states evicted while the blocks are still there: confirm answers 0, and a scheduler that does not ask gets a fallback
    model, cache = ToyModel(break_restore), make_cache(capacity=1)
    s = ToyScheduler(CacheDriver(model, cache))
    a = toks(400)
    _, ga, _ = check("A", s, a, 70, 0)                             # crosses 448: the single slot now holds a decode boundary
    assert len(cache.store) == 1
    check("A + other continuation", s, a + toks(40), 5, 0)         # the state at 384 was pushed out
    cache.store.clear()
    before = dict(model.count)
    prompt = a + toks(20)                                          # a scheduler without the confirm hook reuses 384 tokens
    f, g, c = s.run(prompt, 6, ask=False)
    assert c == 384 and (f, g) == reference(prompt, 6), "fallback: the outputs differ from a run without the cache"
    assert cache.stats["fallbacks"] == 1 and model.count["prefill tokens"] - before["prefill tokens"] == len(prompt)
    out.append(("no state for a reused prefix", "full prefill over the reused blocks, same logits"))

    # 6. steps the tracker cannot place (warm-up, an unknown sequence) must not produce states
    model, cache = ToyModel(break_restore), make_cache(min_tokens=64)
    model.page_table = list(range(8))
    model.state = (None, None, None)
    for pos in range(0, 200):                                      # decode from position 0 without a prefill
        cache.before_decode_step(model, 7, pos)
        model.step(7, pos)
    assert len(cache.store) == 0 and model.count["snapshots"] == 0
    logits, _ = model.prefill(toks(100), 100, [])                  # a prefill the cache did not see (the warm-up path)
    cache.tracker.reset()
    for pos in range(100, 140):
        cache.before_decode_step(model, 9, pos)
        model.step(9, pos)
    assert len(cache.store) == 0 and model.count["snapshots"] == 0
    out.append(("steps without a known history", "no state read, nothing stored"))

    # 7. a request that stops exactly on a boundary: its state is read when the next request arrives
    model, cache = ToyModel(break_restore), make_cache()
    s = ToyScheduler(CacheDriver(model, cache))
    p = toks(250)
    _, g, _ = check("ends on a boundary", s, p, 71, 0)             # 250 + 70 fed tokens = 320 processed
    assert cache.tracker.n == 320 and cache.tracker.key(320) not in cache.store
    before = dict(model.count)
    f, g2, c = check("continues it", s, p + g[:-1] + [g[-1]] + toks(30), 20, 320)
    assert model.count["prefill tokens"] == before["prefill tokens"]
    out.append(("a sequence that stops on a block boundary", "state read before the next prefill, 320 tokens served"))

    # 8. decode states off: generation crosses boundaries without reading; the prompt's boundary is still kept
    model, cache = ToyModel(break_restore), make_cache(decode_snapshots=False)
    s = ToyScheduler(CacheDriver(model, cache))
    p = toks(320)                                                  # the prompt itself ends on a boundary
    _, g, _ = check("prompt of 320", s, p, 200, 0)
    assert model.count["snapshots"] == 0 and len(cache.store) == 1
    f, g2, c = check("its continuation", s, p + g[:-1] + toks(20), 10, 320)
    out.append(("INKLING_PREFIX_DECODE=0", "no reads while generating; the hit ends at the prompt's boundary"))

    # 9. a device copy fails: the cache switches itself off and the request is still answered correctly
    class Failing(ToyModel):
        def restore(self, states):
            raise RuntimeError("copy_host_to_device_tensor failed")
    model, cache = Failing(), make_cache()
    s = ToyScheduler(CacheDriver(model, cache))
    p = toks(300)
    _, g, _ = check("before the failure", s, p, 100, 0)
    f, g2, c = check("restore raises", s, p + g[:-1] + toks(20), 10, 384)   # confirmed, then served by a full prefill
    assert not cache.enabled and any("switched off" in line for line in cache.lines)
    check("after the failure", s, p + g[:-1] + toks(25), 10, 0)
    out.append(("a failing restore", "switched off, full prefill, same answer"))
    return out


def main():
    keys = prefix_cache.prefix_keys(prefix_cache.as_ints(list(range(200)), 200), BLOCK)
    assert sorted(keys) == [64, 128, 192] and len(set(keys.values())) == 3
    tr = prefix_cache.Tracker(BLOCK)
    tr.start(prefix_cache.as_ints(list(range(100)), 100))
    for pos in range(100, 200):
        assert tr.push(pos, pos)
    assert tr.keys == keys, "a digest built token by token must equal the digest of the whole prefix"
    assert not tr.push(0, 5) and not tr.valid

    for name, what in scenarios():
        print(f"  {name}: {what}")

    try:                                                           # the test's own sensitivity: a wrong restore must be noticed
        scenarios(break_restore=True)
    except AssertionError as e:
        print(f"  with two rows of a restored state exchanged the comparison fails, as it must: {str(e)[:110]}")
    else:
        raise AssertionError("a state restored wrongly went unnoticed: the toy model does not depend on its state")
    print("prefix cache: OK")


if __name__ == "__main__":
    main()
