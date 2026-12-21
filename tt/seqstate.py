# SPDX-License-Identifier: MIT
"""What a sequence owns on the device besides its KV blocks, as something that can be read and put back.

A decode step is a function of the token, the position, the page table, the KV cache and one more thing: the last
k-1 inputs of every short convolution (k = 4; K, V, post-attention and post-MLP convolution of each of the 48
layer visits: 192 convolutions, 3.8 MB as float32). Everything else a step writes it writes before it reads it
(the block bank, the sink column, the mask pieces). The convolution state lives in the tensor the decode path of
that convolution updates in place:

    head.state    [1, k-1, H, hd]   sliding K/V with a head program (tt/kernels/headrows.py)
    state         [1, 1, k-1, C]    the op chain

always the inputs x[t-1], x[t-2], x[t-3], most recent first. A prefill ends by writing both forms from its
last rows, so `restore` does the same: after it, the device is where a prefill of exactly that many tokens would
have left it.

    rows = snapshot(model)          # 192 host tensors [k-1, C]
    restore(model, rows)

Both are buffer copies between host and device (`ttnn.to_torch`, `ttnn.copy_host_to_device_tensor`): no device
program runs and nothing is allocated on the device, so they are safe next to a captured decode trace.

During a prefill the state at an inner position is a slice of the convolution's input. `Capture` collects those
slices for chosen positions (multiples of 32, in practice block boundaries) while the prefill runs:

    cap = Capture([256, 512])
    logits = model.prefill(tokens, page_table, n_real=n, capture=cap)
    by_position = cap.read(model)   # {256: rows, 512: rows}

That adds one tile-aligned slice and one host read per convolution and position to the prefill; nothing stays
on the device.

Users: tt/prefix_cache.py (prefix caching in the vLLM adapter). A second sequence slot would use the same two calls.
"""
import contextlib

import torch
import ttnn

_ACTIVE = None          # the Capture of the prefill that is running, if any


def convs(model):
    """Every short convolution of the model in a fixed order: per layer, per pass: K, V, post-attention, post-MLP."""
    out = []
    for layer in model.layers:
        for P in layer.passes:
            out += attention_convs(P.attn) + [P.post_attn_conv, P.post_mlp_conv]
    return out


def attention_convs(attn):
    return [attn.weights.k_conv, attn.weights.v_conv]


def channels(conv):
    return conv.channels if hasattr(conv, "channels") else conv.C


def live_form(conv):
    """Select the state updated by this convolution during decode."""
    return "head" if getattr(conv, "head", None) is not None else "chain"


def read_rows(conv):
    """The convolution's last k-1 inputs as a host tensor [k-1, C] float32, most recent first."""
    k, C = conv.k, channels(conv)
    form = live_form(conv)
    if form == "head":
        t = ttnn.to_torch(conv.head.state).float().reshape(k - 1, C)
    else:
        t = ttnn.to_torch(conv.state).float().reshape(k - 1, C)
    return t.contiguous().clone()


def _copy(values, device_tensor):
    host = ttnn.from_torch(values.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
    ttnn.copy_host_to_device_tensor(host, device_tensor)


def write_rows(conv, rows):
    """Put [k-1, C] rows back into every form of the state this convolution has (what the end of a prefill does)."""
    k, C = conv.k, channels(conv)
    rows = rows.to(torch.float32).reshape(k - 1, C)
    _copy(rows.reshape(1, 1, k - 1, C), conv.state)
    head = getattr(conv, "head", None)
    if head is not None and head.state is not None:
        _copy(rows.reshape(1, k - 1, head.H, head.hd), head.state)


def snapshot(model_or_convs):
    """Host copies of all convolution states, in the order of `convs`."""
    cs = model_or_convs if isinstance(model_or_convs, (list, tuple)) else convs(model_or_convs)
    return [read_rows(c) for c in cs]


def restore(model_or_convs, rows):
    cs = model_or_convs if isinstance(model_or_convs, (list, tuple)) else convs(model_or_convs)
    if len(rows) != len(cs):
        raise ValueError(f"seqstate.restore: {len(rows)} states for {len(cs)} convolutions")
    for c, r in zip(cs, rows):
        if tuple(r.shape) != (c.k - 1, channels(c)):
            raise ValueError(f"seqstate.restore: a state of shape {tuple(r.shape)} for a convolution with "
                             f"{c.k - 1} x {channels(c)}")
    for c, r in zip(cs, rows):
        write_rows(c, r)


def nbytes(rows):
    return sum(r.numel() * r.element_size() for r in rows)


class Capture:
    """The convolution states at inner positions of one prefill. positions: token counts n (multiples of 32) for
    which the state "after n tokens" is wanted; each must not exceed the real length of the prompt.
    Each state is read to the host as soon as its convolution has run and the device slice is freed again, so a
    capture never holds more than one 32-row slice on the device (a long prefill has little DRAM to spare)."""

    def __init__(self, positions):
        self.positions = tuple(sorted({int(n) for n in positions}))
        for n in self.positions:
            if n < 32 or n % 32:
                raise ValueError(f"seqstate.Capture: position {n} is not a positive multiple of 32")
        self.taken = {n: {} for n in self.positions}          # position -> id(conv) -> host rows [k-1, C]

    def take(self, conv, xf, n_real):
        """Called by a convolution's prefill branch with its float32 input [1,1,S,C] (rows = positions)."""
        C = channels(conv)
        for n in self.positions:
            if n > n_real:
                raise ValueError(f"seqstate.Capture: position {n} is beyond the prompt's {n_real} real tokens")
            t = ttnn.slice(xf, [0, 0, n - 32, 0], [1, 1, n, C])                # the tile row that ends at n
            tile = ttnn.to_torch(t).float().reshape(32, C)
            ttnn.deallocate(t)
            self.taken[n][id(conv)] = tile[[31 - j for j in range(conv.k - 1)]].contiguous().clone()   # x[n-1], x[n-2], x[n-3]

    def read(self, model_or_convs):
        """{position: rows}, rows as `snapshot` gives them (the order of `convs`)."""
        cs = model_or_convs if isinstance(model_or_convs, (list, tuple)) else convs(model_or_convs)
        out = {}
        for n in self.positions:
            got = self.taken[n]
            missing = [i for i, c in enumerate(cs) if id(c) not in got]
            if missing:
                raise RuntimeError(f"seqstate.Capture: {len(missing)} of {len(cs)} convolutions did not report position {n} "
                                   f"(first: index {missing[0]}); the prefill did not run them")
            out[n] = [got[id(c)] for c in cs]
        return out


def active():
    return _ACTIVE


@contextlib.contextmanager
def capturing(capture):
    """Make `capture` (or None) the one the convolutions report to while the block runs."""
    global _ACTIVE
    previous, _ACTIVE = _ACTIVE, capture
    try:
        yield capture
    finally:
        _ACTIVE = previous
