"""Original routed matrix multiplication on interleaved BFP8 expert weights."""
from pathlib import Path

import ttnn
from .worker_grid import row_major_workers


def project(x, weights, labels, strip=8, *, active, penalty=4):
    """Multiply each contiguous 32-row BF16 block by its labeled expert matrix.

    Each core processes consecutive blocks over one strip of output columns.
    A weight strip stays in L1 between consecutive blocks with the same label.
    """
    swiglu=False
    sub=8 if strip in (8,24) else 6
    rows, width = x.shape[0], x.shape[1]
    output_width = weights.shape[-1]
    groups = rows // 32
    wave = labels.shape[-1]
    if (rows % 32 or width % 32 or weights.shape[-2] != width or strip < 1 or strip not in (8,12,18,24)
            or output_width % (32 * strip) or labels.shape[0] * wave != groups):
        raise ValueError("Incompatible routed rows, weight strip or label dimensions")
    if (weights.dtype != ttnn.bfloat8_b or x.dtype != ttnn.bfloat16 or labels.dtype != ttnn.uint16
            or x.layout != ttnn.TILE_LAYOUT or weights.layout != ttnn.TILE_LAYOUT
            or labels.layout != ttnn.ROW_MAJOR_LAYOUT):
        raise ValueError("Expected tiled BF16 rows, tiled BFP8_B weights and row-major UINT16 labels")

    device = x.device()
    output = ttnn.allocate_tensor_on_device(ttnn.Shape((rows, output_width//2 if swiglu else output_width)), ttnn.bfloat16,
                                            ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    kt, nt = width // 32, output_width // 32
    grid = device.compute_with_storage_grid_size()
    strips = nt // strip
    bands = min(groups, grid.x * grid.y // strips)
    if bands == 0:
        raise ValueError("One output-column strip per core exceeds this worker grid")
    coords, cores = row_major_workers(grid.x, bands * strips)
    readers, computes, writers = [], [], []
    for i, coord in enumerate(coords):
        band, column = divmod(i, strips)
        first, end = band * groups // bands, (band + 1) * groups // bands
        readers.append((coord, [x.buffer_address(), weights.buffer_address(), labels.buffer_address(),
                                first, end, column * (strip//2 if swiglu else strip)]))
        readers[-1][1].extend([active.buffer_address(),band])
        computes.append((coord, [end - first]))
        writers.append((coord, [output.buffer_address(), first, end, column * (strip//2 if swiglu else strip)]))

    def accessor(tensor):
        return list(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())

    def kernel(name, config, constants, runtime):
        path=Path(__file__).with_suffix("")/name
        return ttnn.KernelDescriptor(kernel_source=str(path), core_ranges=cores,
                                     config=config, compile_time_args=constants, runtime_args=runtime,
                                     defines=[("GROUPS",str(groups)),("BANDS",str(bands)),("PENALTY",str(penalty))])

    config = ttnn.ComputeConfigDescriptor()
    config.math_fidelity = ttnn.MathFidelity.HiFi2
    config.math_approx_mode = False
    config.fp32_dest_acc_en = True
    config.dst_full_sync_en = strip > 4
    reader_args = [kt, nt, strip, wave] + accessor(x) + accessor(weights) + accessor(labels) + accessor(active)
    kernels = [
        kernel("reader.cpp", ttnn.ReaderConfigDescriptor(), reader_args, readers),
        kernel("matmul.cpp", config, [kt, strip,sub], computes),
        kernel("writer.cpp", ttnn.WriterConfigDescriptor(), [nt//2 if swiglu else nt, strip//2 if swiglu else strip] + accessor(output), writers),
    ]

    def cb(index, pages, dtype, size):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size)
        return ttnn.CBDescriptor(total_size=pages * size, core_ranges=cores, format_descriptors=[fmt])

    buffers = [cb(0, 2 * kt, ttnn.bfloat16, 2048), cb(1, kt * strip, ttnn.bfloat8_b, 1088),
               cb(2, 2 * strip, ttnn.bfloat16, 2048), cb(3, 1, ttnn.uint32, groups * 2 + 32),cb(4,1,ttnn.uint32,4096),cb(5,1,ttnn.uint32,4096),cb(6,1,ttnn.bfloat16,2048)]
    if swiglu:
        assert strip==8 and nt%8==0
        buffers.append(cb(4,strip,ttnn.bfloat16,2048))
    ttnn.generic_op([x, weights, labels, active, output], ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers))
    return output
