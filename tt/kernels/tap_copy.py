# SPDX-License-Identifier: MIT
"""Move the four target features of a one-slot verification to the fixed draft buffers."""

from pathlib import Path


def shape_ok(n, width):
    return width in (4, 8) and 1 <= n <= width


def copy_prefix(taps, buffers, n, width):
    """Use one program to clear the rejected tail and copy active rows of all four features."""
    import ttnn

    from .slot_row_transfer import _standard_tiles
    from .worker_grid import row_major_workers

    if not shape_ok(n, width) or len(taps) != 4 or len(buffers) != 4:
        return False
    direct = isinstance(taps[0], list)
    if direct:
        if any(len(part) != n for part in taps[:3]):
            return False
        tensors = [*(v for part in taps[:3] for v in part), taps[3], *buffers]
        heights = [1] * (3 * n) + [n] + [width] * 4
    else:
        tensors = [*taps, *buffers]
        heights = [n] * 4 + [width] * 4
    if not all(
        tuple(t.shape) == (1, 1, heights[i], 2304)
        and t.dtype == ttnn.float32 and t.memory_config() == ttnn.DRAM_MEMORY_CONFIG and _standard_tiles(t)
        for i, t in enumerate(tensors)
    ):
        return False

    device = tensors[0].device()
    grid = device.compute_with_storage_grid_size()
    cols = 2304 // 32
    workers = min(cols, grid.x * grid.y)
    _, cores = row_major_workers(grid.x, workers, grouped=True)
    spec = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=4096)
    scratch = ttnn.CBDescriptor(core_ranges=cores, total_size=4096, format_descriptors=[spec])
    mover = ttnn.KernelDescriptor(
        kernel_source=str(Path(__file__).with_suffix("") / "copy.cpp"),
        core_ranges=cores, config=ttnn.ReaderConfigDescriptor(),
        compile_time_args=[n, width, int(direct), *ttnn.TensorAccessorArgs(tensors[0]).get_compile_time_args()],
        common_runtime_args=[cols, workers, grid.x, *(v.buffer_address() for v in tensors)],
    )
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=[mover], cbs=[scratch]))
    return True
