# SPDX-License-Identifier: MIT
"""Write only the accepted target rows to fixed DSpark context buffers.

The control page contains (start, keep). It can be changed between replays.
The draft reads these buffers only after the program has finished on the same CQ.
"""
from pathlib import Path

import ttnn

from .worker_grid import row_major_workers


def store(keys_values, anchors, caches, last, control):
    """Update three pairs of [1,8,capacity,128] caches and the [1,1,1,2304] anchor."""
    src = [x for pair in keys_values for x in pair]
    dst = [x for pair in caches for x in pair]
    if len(src) != 6 or len(dst) != 6:
        raise ValueError("DSpark requires three pairs of K and V tensors")
    rows, capacity = src[0].shape[2], dst[0].shape[2]
    if (not 0 < rows <= capacity or capacity % 32 or
            any(tuple(x.shape) != (1, 8, rows, 128) for x in src) or
            any(tuple(x.shape) != (1, 8, capacity, 128) for x in dst) or
            tuple(anchors.shape) != (1, 1, rows, 2304) or tuple(last.shape) != (1, 1, 1, 2304)):
        raise ValueError("Invalid DSpark context shapes")
    src.append(anchors)
    dst.append(last)
    if any(x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT or
           x.memory_config() != ttnn.DRAM_MEMORY_CONFIG for x in src + dst):
        raise ValueError("Context buffers must be interleaved BF16 DRAM tiles")
    if (tuple(control.shape) != (1, 16) or control.dtype != ttnn.int32 or
            control.layout != ttnn.ROW_MAJOR_LAYOUT or control.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
        raise ValueError("Expected one row-major DRAM control page")
    grid = last.device().compute_with_storage_grid_size()
    jobs = 6 * 8 * 4 + 72
    count = min(jobs, grid.x * grid.y)
    coords, cores = row_major_workers(grid.x, count, grouped=True)
    addresses = [t.buffer_address() for t in [control, *src, *dst]]
    rt = [(c, [i, *addresses]) for i, c in enumerate(coords)]
    ct = [rows, capacity, count, *ttnn.TensorAccessorArgs(control).get_compile_time_args(),
          *ttnn.TensorAccessorArgs(last).get_compile_time_args()]
    kernel = ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix("") / "store.cpp"),
                                   core_ranges=cores, compile_time_args=ct, runtime_args=rt, defines=[],
                                   config=ttnn.ReaderConfigDescriptor())
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=2112)
    cb = ttnn.CBDescriptor(core_ranges=cores, total_size=2112, format_descriptors=[fmt])
    ttnn.generic_op([control, *src, *dst], ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb]))


class Metadata:
    """Fixed buffers for one verified block and the following proposal. Only the control page is uploaded."""

    def __init__(self, device, capacity, rows, cfg, *, window_angles=False):
        import torch
        if capacity < 32 or capacity % 32 or not 1 <= rows <= 8:
            raise ValueError("Invalid replay shape")
        self.rows, self.capacity = rows, capacity
        self.window = cfg["sliding_window_size"]
        freq = cfg["rope_theta"] ** (-torch.arange(0, 128, 2, dtype=torch.float32) / 128)
        from .draft_angles import DraftAngles, PAGE, angles
        self.angle_page = DraftAngles(capacity, freq) if window_angles else None
        table = angles(freq, 0, PAGE if window_angles else capacity)
        self.table = ttnn.from_torch(table, device=device, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.control = ttnn.zeros((1, 16), device=device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.anchor = ttnn.zeros((1, 1), device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

        def pair(m, n, dtype):
            return tuple(ttnn.zeros((1, 1, m, n), device=device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
                         for _ in range(2))

        self.context = pair(rows, 128, ttnn.float32)
        self.query = pair(32, 128, ttnn.float32)
        self.masks = pair(32, min(capacity, 4096) + 32, ttnn.bfloat16)

    def submit(self, start, keep, token, *, prefill=False):
        import torch
        if (start < 0 or keep < 0 or start + keep > self.capacity or not prefill and keep > self.rows
                or token < 0):
            raise ValueError("Invalid draft update")
        host = ttnn.from_torch(torch.tensor([[start, keep, token] + [0] * 13], dtype=torch.int32),
                               dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(host, self.control)

    def prepare(self):
        if self.capacity > 4096:
            raise ValueError("Large draft contexts require packed control")
        grid = self.table.device().compute_with_storage_grid_size()
        count = min(grid.x * grid.y, 16 + 2 * (self.capacity // 32 + 1))
        coords, cores = row_major_workers(grid.x, count, grouped=True)
        data = [self.control, self.table, *self.context, *self.query, *self.masks, self.anchor]
        pointers = [x.buffer_address() for x in data]
        runtime = [(c, [i, *pointers]) for i, c in enumerate(coords)]
        ct = [self.rows, self.capacity, self.window, count]
        for tensor in (self.control, self.table, self.context[0], self.masks[0], self.anchor):
            ct.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
        kernel = ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix("") / "metadata.cpp"),
                                       core_ranges=cores, compile_time_args=ct, runtime_args=runtime, defines=[],
                                       config=ttnn.ReaderConfigDescriptor())
        fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=4160)
        cb = ttnn.CBDescriptor(core_ranges=cores, total_size=4160, format_descriptors=[fmt])
        ttnn.generic_op(data, ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb]))
