# SPDX-License-Identifier: MIT
"""Frozen, sequence-ordered copies of pooled K/V and one DSpark ring.

The scheduler can recycle every page. No saved address points into a live
request. Each restore receives a complete new page table.
"""
from pathlib import Path

import torch
import ttnn

from .worker_grid import row_major_workers


def storage_like(t, leading=None):
    mc = t.memory_config()
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("A prefix checkpoint requires interleaved DRAM")
    shape = list(t.shape)
    if leading is not None:
        shape[0] = leading
    return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), t.dtype, t.layout, t.device(), mc)


class PrefixTiles:
    """Opaque copies preserve compressed tiles including their shared exponents."""

    def __init__(self, global_kv, draft_kv, *, blocks, capacity, slots):
        if not (1 <= capacity <= min(2048, blocks) and 1 <= slots <= 16):
            raise ValueError("Invalid prefix capacity")
        self.capacity = capacity
        self.blocks = blocks
        self.slots = slots
        self.arrays = []
        self.args = []
        self.global_count = len(global_kv)
        self.count = self.global_count + len(draft_kv)
        if not 0 < self.global_count <= self.count <= 50:
            raise ValueError("Unexpected number of K/V tensors")
        if len({t.buffer_address() for t in [*global_kv, *draft_kv]}) != self.count:
            raise ValueError("Aliased K/V tensors")
        for i, src in enumerate([*global_kv, *draft_kv]):
            shape = tuple(src.shape)
            shared = i < self.global_count
            if shared:
                if shape[0] < blocks or shape[1:] != (8, 64, 128):
                    raise ValueError("Expected eight global K/V heads with 64 positions and 128 features")
            elif len(shape) != 4 or shape[0] != slots or shape[1] != 8 or shape[2] % 32 or shape[3] != 128:
                raise ValueError("Expected slot-major draft K/V")
            page = src.buffer_page_size()
            unit = src.buffer_num_pages() // shape[0]
            if (page not in (576, 1088, 2048) or src.layout != ttnn.TILE_LAYOUT or
                    unit * shape[0] != src.buffer_num_pages() or (shared and unit != 64)):
                raise ValueError("Expected interleaved BFP4, BFP8 or BF16 K/V tiles")
            dst = storage_like(src, capacity if shared else 1)
            if dst.buffer_page_size() != page or dst.buffer_num_pages() != unit * dst.shape[0]:
                raise ValueError("Inconsistent checkpoint geometry")
            self.arrays.extend([src, dst])
            self.args.extend([src.buffer_address(), dst.buffer_address(), page, unit])
        dev = global_kv[0].device()
        self.words = (capacity + 15) // 16 * 16
        self.index = ttnn.from_torch(torch.zeros(1, self.words, dtype=torch.int32),
                                     dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        if self.index.buffer_page_size() != 4*self.words or self.index.buffer_num_pages() != 1:
            raise ValueError("Unexpected prefix map layout")
        grid = dev.compute_with_storage_grid_size()
        self.workers = min(96, grid.x * grid.y)
        self.coords, self.cores = row_major_workers(grid.x, self.workers, grouped=True)

    def transfer(self, pages, slot, *, restore):
        n = len(pages)
        if (not 0 <= slot < self.slots or not 0 < n <= self.capacity or
                len(set(pages)) != n or min(pages) < 0 or max(pages) >= self.blocks):
            raise ValueError("Invalid prefix map or slot")
        table = torch.zeros(1, self.words, dtype=torch.int32)
        table[0, :n] = torch.tensor(pages, dtype=torch.int32)
        tensor = ttnn.from_torch(table, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(tensor, self.index)
        args = [n, slot, int(restore), self.index.buffer_address(), *self.args]
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(Path(__file__).with_suffix("") / "copy.cpp"), core_ranges=self.cores,
            compile_time_args=[self.workers, 4*self.words, self.global_count, self.count],
            runtime_args=[(c, [i, *args]) for i, c in enumerate(self.coords)],
            config=ttnn.WriterConfigDescriptor())
        fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=65536)
        scratch = ttnn.CBDescriptor(total_size=65536, core_ranges=self.cores, format_descriptors=[fmt])
        ttnn.generic_op([self.index, *self.arrays], ttnn.ProgramDescriptor(kernels=[kernel], cbs=[scratch]))
