"""Run our FP32 decode head reduction on successive prefill tokens across the grid."""

import ttnn
from .worker_grid import kernel_path, row_major_workers
from . import headrows
from .rownorm import _vector_unpack_mode


def normalize(x, *, threshold=None, epsilon=1e-6):
    tokens, heads, width = x.shape
    assert 0 < heads <= 32 and width in (32, 64, 96, 128)
    assert x.layout == ttnn.TILE_LAYOUT and x.dtype == ttnn.float32
    device = x.device()
    out = ttnn.allocate_tensor_on_device(x.shape, x.dtype, x.layout, device, ttnn.DRAM_MEMORY_CONFIG)
    grid = device.compute_with_storage_grid_size()
    workers = min(tokens, grid.x * grid.y)
    coordinates, cores = row_major_workers(grid.x, workers)
    intervals = [(c, i*tokens//workers, (i+1)*tokens//workers) for i, c in enumerate(coordinates)]
    tiles = width // 32

    def transfer(tensor, config, defines):
        return ttnn.KernelDescriptor(kernel_source=kernel_path(__file__, "transfer.cpp"),
            core_ranges=cores, config=config, defines=defines,
            compile_time_args=[tiles, *ttnn.TensorAccessorArgs(tensor).get_compile_time_args()],
            runtime_args=[(c, [tensor.buffer_address(), start, end]) for c, start, end in intervals])

    compute = ttnn.ComputeConfigDescriptor()
    compute.math_fidelity = ttnn.MathFidelity.HiFi4
    compute.math_approx_mode = False
    compute.fp32_dest_acc_en = True
    modes = [ttnn.UnpackToDestMode.Default] * headrows.NUM_CBS
    for index in (headrows.CB_X, headrows.CB_STAT):
        modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)
    scale = 1 / width if threshold is None else threshold
    kernel = ttnn.KernelDescriptor(kernel_source=kernel_path(__file__, "../headrows/compute.cpp"),
        core_ranges=cores, config=compute, defines=[("HEADROWS_PREFILL", "1")],
        compile_time_args=[*range(7), heads, width, 0, int(threshold is None),
                           headrows.f32_bits(scale), headrows.f32_bits(epsilon)],
        runtime_args=[(c, [end-start]) for c, start, end in intervals])
    buffers = []
    for index, pages in ((headrows.CB_X, 2*tiles), (headrows.CB_STAT, 1), (headrows.CB_OUT, 2*tiles)):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=4096)
        buffers.append(ttnn.CBDescriptor(total_size=pages*4096, core_ranges=cores, format_descriptors=[fmt]))
    kernels = [transfer(x, ttnn.ReaderConfigDescriptor(), []), kernel,
               transfer(out, ttnn.WriterConfigDescriptor(), [("HEADROWS_WRITE", "1")])]
    ttnn.generic_op([x, out], ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers))
    return out
