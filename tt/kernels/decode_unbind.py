"""Split a matrix of mixed messages into the tile rows consumed by the decoder gates."""
import os
from pathlib import Path

import ttnn
from .worker_grid import decode_workers


def unbind(rows):
    count, width = rows.shape[-2], rows.shape[-1]
    if rows.dtype != ttnn.float32 or width % 32 or not 1 <= count <= 64:
        raise ValueError("Expected up to 64 float32 messages with tile-aligned width")
    device = rows.device()
    outputs = [
        ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, 1, width)), ttnn.float32,
                                       ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
        for _ in range(count)
    ]
    columns = width // 32
    jobs = columns * ((count + 31) // 32)
    grid = device.compute_with_storage_grid_size()
    workers = min(grid.x * grid.y, jobs)
    coords, cores = decode_workers(grid.x, workers)
    addresses = [rows.buffer_address(), *(out.buffer_address() for out in outputs)]
    # INKLING_UNBIND_ROWS=1: only row 0 of each output tile, the message; read per call.
    defines = [("ROW_ONLY", "1")] if os.getenv("INKLING_UNBIND_ROWS") == "1" else []
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(Path(__file__).with_suffix("") / "split.cpp"), defines=defines,
        core_ranges=cores, config=ttnn.ReaderConfigDescriptor(),
        compile_time_args=[columns, count, workers, *ttnn.TensorAccessorArgs(rows).get_compile_time_args(),
                           *ttnn.TensorAccessorArgs(outputs[0]).get_compile_time_args()],
        runtime_args=[(c, [i, *addresses]) for i, c in enumerate(coords)])
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=4096)
    cb = ttnn.CBDescriptor(total_size=8192, core_ranges=cores, format_descriptors=[fmt])
    ttnn.generic_op([rows, *outputs], ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb]))
    return outputs
