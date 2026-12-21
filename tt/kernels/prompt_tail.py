# SPDX-License-Identifier: MIT
"""Preserve the small continuation's matmul grouping on a combined 4K+128 pass."""

from pathlib import Path

import ttnn


def restore_tail(x, weight, out, ck):
    # The 128-row TTNN projections accumulate in pairs. A larger projection
    # accumulates one K tile at a time. Only these two output panels differ.
    width = weight.shape[-1]
    grid = out.device().compute_with_storage_grid_size()
    if (
        (grid.x, grid.y) != (11, 10)
        or tuple(out.shape) != (1, 1, 4224, width)
        or (x.shape[-1], width) not in ((2304, 6560), (3072, 2304))
        or out.layout != ttnn.TILE_LAYOUT
        or out.dtype != ttnn.float32
        or x.dtype != ttnn.bfloat16
        or weight.dtype != ttnn.bfloat16
        or out.is_sharded()
        or x.shape[-2] != 4224
    ):
        raise ValueError("Unsupported 4K continuation projection")
    suffix = x[:, :, 4096:, :]
    if suffix.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
        suffix = ttnn.to_memory_config(suffix, ttnn.DRAM_MEMORY_CONFIG)
    corrected = ttnn.matmul(suffix, weight, compute_kernel_config=ck, dtype=ttnn.float32)
    workers = grid.x * grid.y
    count = 4 * (width // 32)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=4096)
    scratch = ttnn.CBDescriptor(
        core_ranges=cores, total_size=4096 * ((count + workers - 1) // workers), format_descriptors=[fmt]
    )
    ct = [
        grid.x,
        workers,
        count,
        *ttnn.TensorAccessorArgs(corrected).get_compile_time_args(),
        *ttnn.TensorAccessorArgs(out).get_compile_time_args(),
    ]
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(Path(__file__).with_suffix(".cpp")),
        core_ranges=cores,
        config=ttnn.ReaderConfigDescriptor(),
        compile_time_args=ct,
        common_runtime_args=[corrected.buffer_address(), out.buffer_address()],
    )
    ttnn.generic_op([corrected, out], ttnn.ProgramDescriptor(kernels=[kernel], cbs=[scratch]))
