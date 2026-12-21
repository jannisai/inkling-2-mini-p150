# SPDX-License-Identifier: MIT
"""Stream the next visit's Q, K and V strips alongside small expert programs.

The current visit owns at most 36 workers in these programs. Each spare
projection worker reads only its own next K tiles, directly into its shard
of the next projection's input CB. The small reads have priority. All NoC
operations finish before the program returns.

This state exists only while Python assembles one grouped body or captures
its trace. A trace contains concrete addresses and no host handoffs.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import os

from .worker_grid import routed_worker_ranges

_ACTIVE = ContextVar("inkling_next_qkv", default=None)
# Prefix lengths in K tiles, and short head starts in P150a worker cycles
# for latency-sensitive row reads. No correctness dependency on timing.
_SCHEDULE = {
    "heads": (6, 6450),
    "attention_tail": (6, 4400),
    "message": (12, 13700),
    "route": (6, 1800),
    "activation": (18, 0),
    "expert_tail": (6, 4400),
}
K_TILES, STRIP, BANKS = 72, 4, 8
WORKERS = 72
WIDTHS = (6560, 1024, 1024)


def first_page(column, before):
    """Bank-interleaved storage, four adjacent tiles per bank and K row."""
    group, offset = divmod(column, STRIP * BANKS)
    return (group * K_TILES + before) * STRIP * BANKS + offset % BANKS


def row_workers(busy):
    """Disjoint row-major complement of the dense workers on the P150a."""
    return [(x, y) for y in range(10) for x in range(11) if (x, y) not in busy]


def schedule(name, workers, before):
    limit, cycles = _SCHEDULE[name]
    if name == "activation":
        # Reserve 72 workers for projection strips. A busy activation
        # worker drains its assigned tiles in the original order.
        workers = min(36, workers)
    if workers > 38 or before + limit > K_TILES:
        return None
    return workers, limit, cycles


@contextmanager
def stage_next(follows):
    """Only stage when every row uses the same successor's projection."""
    stage = None
    # In a wide visit some row programs already use more than the 38
    # remaining cores. schedule() skips each of those independently.
    limit = 8 if os.getenv("INKLING_STAGE_WIDE") == "1" else 4
    if (os.getenv("INKLING_STAGE_QKV") == "1" and 2 <= len(follows) <= limit
            and all(f is not None for f in follows)):
        from . import dense_stream

        if (dense_stream.stream_split("qkv") and dense_stream.BLOCK == 6 and not dense_stream.stream_ahead()
                and os.getenv("INKLING_DENSE_MAP_QKV") == "split"):
            streams = [f[0].attn._stream() for f in follows]
            if streams[0] is not None and all(s is streams[0] for s in streams):
                stage = _Stage.create(streams[0])
    token = _ACTIVE.set(stage)
    try:
        yield stage
    finally:
        _ACTIVE.reset(token)


def append_reads(name, count):
    """Return a temporary worker assignment for this call, or use its existing one."""
    stage = _ACTIVE.get()
    return stage.assign(name, count) if stage is not None else None


class Assignment:
    def __init__(self, coords, kernel, tensors):
        self.coords = coords
        self.cores = routed_worker_ranges(coords, True)
        self.kernel = kernel
        self.tensors = tensors


class _Stage:
    @classmethod
    def create(cls, stream):
        import ttnn

        weights = (stream.q, stream.k, stream.v)
        device = weights[0].tensor.device()
        grid = device.compute_with_storage_grid_size()
        if ((grid.x, grid.y) != (11, 10) or tuple(w.width for w in weights) != WIDTHS
                or weights[0].tensor.dtype not in (ttnn.bfloat8_b, ttnn.bfloat4_b)
                or any(w.tensor.dtype != weights[0].tensor.dtype or w.banks != BANKS
                       or w.k != 32 * K_TILES or w.strip != STRIP for w in weights)):
            return None
        return cls(weights, device)

    def __init__(self, weights, device):
        self.weights, self.device = weights, device
        self.store = None
        self.depth = 0

    def _allocate(self):
        import ttnn
        from .dense_stream import _plan

        plan = _plan(self.device, tuple(w.shape for w in self.weights), True)
        self.jobs = [(c, w, col) for w, (_, _, dirs) in zip(self.weights, plan) for c, col, _ in dirs[0][0]]
        busy = {(c.x, c.y) for c, _, _ in self.jobs}
        if len(self.jobs) != WORKERS or len(busy) != WORKERS:
            raise ValueError("The projection needs 72 distinct local shards")
        self.grid = routed_worker_ranges([c for c, _, _ in self.jobs], True)
        self.spare = [ttnn.CoreCoord(x, y) for x, y in row_workers(busy)]
        shards = ttnn.ShardSpec(self.grid, [K_TILES * 32, STRIP * 32], ttnn.ShardOrientation.ROW_MAJOR)
        memory = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shards)
        self.store = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, WORKERS * K_TILES * 32, STRIP * 32]), self.weights[0].tensor.dtype,
            ttnn.TILE_LAYOUT, self.device, memory)

    def assign(self, name, count):
        import ttnn

        # The BFP4 streamer is already ahead of its activation here.
        if name == "heads" and (self.weights[0].tensor.dtype != ttnn.bfloat8_b
                                or os.getenv("INKLING_STAGE_HEADS") != "1"):
            return None
        part = schedule(name, count, self.depth)
        if part is None:
            return None
        if self.store is None:
            self._allocate()
        workers, rows, stagger = part
        local = self.store.buffer_address() + self.depth * STRIP * self.weights[0].tile_bytes
        args = [(c, [w.tensor.buffer_address(), first_page(col, self.depth), local, stagger])
                for c, w, col in self.jobs]
        self.depth += rows
        cfg = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)
        read = ttnn.KernelDescriptor(
            kernel_source=str(Path(__file__).with_name("dense_row") / "stage.cpp"),
            core_ranges=self.grid,
            compile_time_args=[rows, self.weights[0].tile_bytes, *ttnn.TensorAccessorArgs(self.weights[0].tensor).get_compile_time_args()],
            runtime_args=args, config=cfg)
        return Assignment(self.spare[:workers], read, [w.tensor for w in self.weights] + [self.store])

    def release(self):
        """End this prefix's lifetime after enqueuing the consuming projection.

        The successor uses a distinct staging object. This releases only the
        Python reference in the current trace, never a live tensor directly.
        """
        self.store = None
        self.depth = 0

    def prefix(self, stream):
        if not self.depth:
            return None
        current = stream.q, stream.k, stream.v
        if any(a.tensor.buffer_address() != b.tensor.buffer_address() for a, b in zip(self.weights, current)):
            return None
        return self.store, self.depth
