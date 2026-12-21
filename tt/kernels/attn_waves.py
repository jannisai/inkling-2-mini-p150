# SPDX-License-Identifier: MIT
"""Balance KV head workers across rows independently of the matrix input split.

A two-wave projection reads two tensors of at most 16 rows. Attention workers
already accept a per-row destination. Dispatch across the boundary and have
each writer land directly in its own input tensor. Keeping the split count
constant makes each row's reduction order independent of its physical slot.
"""
from contextvars import ContextVar
import os


# Set only while building the long-context verification trace. A replay
# selects the recorded trace and never mutates the process environment.
_LONG = ContextVar("inkling_long_attention", default=False)
_PAIR = ContextVar("inkling_solo_pair", default=False)
_GROUP = ContextVar("inkling_group_pair", default=False)
LONG_AT = 12288


def pair_widths():
    """Extra one-sequence traces. Other batch widths keep their own KV maps."""
    if (os.getenv("INKLING_POOL_PAIR_ATTENTION") == "1" and allow_long()
            and os.getenv("INKLING_ATTN_TABLE_SHIFTS") == "1"):
        return (3, 4, 8)
    return ()


def pair_safe(position, width):
    """Adjacent queries that share a reader must end in the same 32-key tile.

    Adjacent pairs may straddle a tile *between* the pairs. The reader
    partitions peer exchange by tile on each replay. Check padded slots
    too, since even an ultimately rejected draft writes K/V.
    """
    return (position >= 0 and width in (3, 4, 8) and
            (position % 2 == 0 or (position % 32) + (width & ~1) <= 32))


def solo_trace(position, width, long_at, paired_widths):
    """Select an already captured verification program for one request."""
    if long_at is not None:
        if width in paired_widths and (width == 8 or position >= long_at) and pair_safe(position, width):
            return "solo-pair"
        if width == 8 and position >= long_at:
            return "solo-long"
    return "solo"


def capture_pair(call, *args):
    flag = _PAIR.set(True)
    try:
        return call(*args)
    finally:
        _PAIR.reset(flag)


def group_pair_safe(lengths, live, count):
    """Check both absolute positions for each pair in the packed trace.

    Inactive slots use scratch positions 0 and 1. An active slot with a
    single live token still writes a second, padded candidate at pos + 1.
    """
    return all(not live[i] or (lengths[i] >= 0 and lengths[i] % 32 != 31)
               for i in range(count))


def capture_group(call, *args):
    flag = _GROUP.set(True)
    try:
        return call(*args)
    finally:
        _GROUP.reset(flag)


def allow_long():
    return (os.getenv("INKLING_POOL_LONG_WAVES") == "1" and enabled()
            and os.getenv("INKLING_ATTN_FULL_PARTS") == "6"
            and os.getenv("INKLING_FULL_NETWORK") == "right"
            and not os.getenv("INKLING_ATTN_FULL_SPLITS"))


def capture_long(call, *args):
    token = _LONG.set(True)
    try:
        return call(*args)
    finally:
        _LONG.reset(token)


def busy_history(lengths, live, count):
    # Inactive or padded slots contribute no history to the decision.
    return sum(lengths[i] for i in range(count) if live[i]) >= count * LONG_AT


def enabled():
    return os.getenv("INKLING_ATTN_WAVES") == "joined"


def plan(count, budget, splits, width=1):
    """Yield (lo, hi, workers per KV head) for equally sized sequence blocks."""
    if not 1 <= count <= 32 or not 1 <= width <= 3 or count % width:
        raise ValueError("Expected complete verification blocks of at most 32 rows")
    capacity = min(count, budget // 8)
    while capacity and splits(capacity, budget) is None:
        capacity -= 1
    if not capacity:
        raise ValueError("Insufficient KV workers")
    if capacity < width:
        width = 1
    slots = count // width
    step = capacity // width
    waves = (slots + step - 1) // step
    q, extra = divmod(slots, waves)
    workers = splits((q + bool(extra)) * width, budget)
    groups = []
    lo = 0
    for i in range(waves):
        hi = lo + (q + (i < extra)) * width
        groups.append((lo, hi, workers))
        lo = hi
    return groups


def allocate(rows):
    import ttnn
    return ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, len(rows), 24 * 128)), ttnn.bfloat16,
                                          ttnn.TILE_LAYOUT, rows[0][0].device(), ttnn.DRAM_MEMORY_CONFIG)


def destinations(out, second, first, count):
    """Return a buffer address and a tile byte offset for each output row."""
    import ttnn
    sizes = [int(t.shape[-2]) for t in (out, second) if t is not None]
    if first < 0 or first + count > sum(sizes):
        raise ValueError("Attention row range exceeds the supplied output matrices")
    if any(tuple(t.shape)[:2] != (1, 1) or t.shape[-1] != 24 * 128 or not 1 <= t.shape[-2] <= 32
           or t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT for t in (out, second) if t is not None):
        raise ValueError("Expected [1,1,rows,3072] BF16 tile outputs")
    if second is not None and (out.memory_config() != second.memory_config()
                               or out.buffer_address() == second.buffer_address()):
        raise ValueError("Paired attention outputs require distinct tensors with matching layout")
    result = []
    for i in range(first, first + count):
        index = i if i < sizes[0] else i - sizes[0]
        address = out.buffer_address() if i < sizes[0] else second.buffer_address()
        result.append((address, (index // 16) * 1024 + (index % 16) * 32))
    return result


def execute(kernel, rows, gate, scale, out, second=None, width=1):
    from . import attn_row
    budget = attn_row._workers(rows[0][0].device())[1]
    if kernel is attn_row and attn_row.verify_pairs(rows):
        # Select the number of partial streams before packing. This keeps
        # the ordering of FP32 reductions independent of the new grouping.
        parts = plan(len(rows), budget, kernel.splits, width)[0][2]
        def same_splits(count, limit):
            return parts if count * 8 * parts <= limit else None
        for lo, hi, n in plan(len(rows)//2, budget, same_splits):
            kernel.attend_many(rows[2*lo:2*hi], gate, scale, out=out, first_row=2*lo,
                               second=second, partitions=n, paired=True)
        return out
    if (_GROUP.get() and kernel is not attn_row and len(rows) in (8, 16, 32)
            and budget == 110 and kernel.reduction_parts(3) == 6):
        # In this trace two rows always belong to one verification request.
        # Keep each adjacent pair together across the projection split.
        step = 16 if len(rows) == 32 else len(rows)
        for lo in range(0, len(rows), step):
            kernel.attend_many(rows[lo:lo+step], gate, scale, out=out, first_row=lo, second=second, paired=True)
        return out
    if (_PAIR.get() and kernel is not attn_row and len(rows) in (3, 4, 8)
            and budget == 110 and kernel.reduction_parts(3) == 6):
        kernel.attend_many(rows, gate, scale, out=out, second=second, paired=True)
        return out
    if (_LONG.get() and kernel is not attn_row and len(rows) in (3, 8, 16, 32)
            and budget == 110 and kernel.reduction_parts(3) == 6):
        # Four rows x eight heads x three workers uses 96 cores. Three
        # rows fit directly. Each worker reduces two of six logical parts.
        waves = [(i, min(i + 4, len(rows)), 3) for i in range(0, len(rows), 4)]
    else:
        waves = plan(len(rows), budget, kernel.splits, width)
    for lo, hi, n in waves:
        kernel.attend_many(rows[lo:hi], gate, scale, out=out, first_row=lo, second=second, partitions=n)
    return out


class Joined:
    def __init__(self):
        self.parts = []

    def add(self, kernel, rows, gate, scale, out):
        if out is None:
            out = allocate(rows)
        self.parts.append((kernel, rows, gate, scale, out))
        return out

    def run(self):
        if len(self.parts) != 2:
            raise ValueError("Both projection inputs must be ready before attention")
        (kernel, left, gate, scale, first), (peer, right, other_gate, other_scale, second) = self.parts
        rows = left + right
        if peer is not kernel or gate != other_gate or scale != other_scale or not kernel.fits_chunks(rows, gate):
            raise ValueError("Incompatible attention inputs across projection groups")
        # KV ownership identifies a run of consecutive rows in the same slot.
        owner = [r[3].buffer_address() for r in rows]
        width = next((i for i, addr in enumerate(owner) if addr != owner[0]), 1)
        if width not in (2, 3) or len(rows) % width or any(
                addr != owner[i // width * width] for i, addr in enumerate(owner)):
            width = 1
        execute(kernel, rows, gate, scale, first, second, width)
        self.parts.clear()
