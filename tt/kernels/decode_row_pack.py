"""Assemble immutable normalized FP32 decode rows into a single tiled K-by-D matrix."""
from pathlib import Path

import ttnn
from .worker_grid import decode_workers


def pack(rows):
    width = rows[0].shape[-1]
    depth = len(rows)
    if not 1 <= depth <= 32 or width % 32:
        raise ValueError("The decode bank must fit in one tile row")
    device = rows[0].device()
    layout = rows[0].memory_config()
    if any(row.memory_config() != layout or row.shape[-2] != 1 for row in rows):
        raise ValueError("Decode bank rows must share a memory layout")
    out = ttnn.allocate_tensor_on_device(ttnn.Shape((1, depth, width)), ttnn.float32,
                                         ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    cols = width // 32
    grid = device.compute_with_storage_grid_size()
    workers = min(cols, grid.x * grid.y)
    coords, cores = decode_workers(grid.x, workers)
    addresses = [out.buffer_address(), *(r.buffer_address() for r in rows)]
    constants = [depth, *ttnn.TensorAccessorArgs(rows[0]).get_compile_time_args(),
                 *ttnn.TensorAccessorArgs(out).get_compile_time_args()]
    kernel = ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix("") / "pack.cpp"),
                                   core_ranges=cores, config=ttnn.ReaderConfigDescriptor(),
                                   compile_time_args=constants,
                                   runtime_args=[(c, [i*cols//workers, (i+1)*cols//workers, *addresses])
                                                 for i, c in enumerate(coords)])
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=4096)
    cb = ttnn.CBDescriptor(total_size=4096, core_ranges=cores, format_descriptors=[fmt])
    ttnn.generic_op([*rows, out], ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb]))
    return out
