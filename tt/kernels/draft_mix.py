# SPDX-License-Identifier: MIT
"""Apply the four DSpark feature combinations to the same four target taps."""
import ttnn

from .headrows import NUM_CBS, f32_bits
from .rownorm import _vector_unpack_mode
from .worker_grid import kernel_path, row_major_workers


def weighted(taps, coefficients):
    if len(taps) != 4 or len(coefficients) != 4 or any(len(r) != 4 for r in coefficients):
        raise ValueError("The draft needs four input features and four mixtures")
    x = taps[0]
    n = int(x.shape[2])
    narrow = x.dtype == ttnn.bfloat16
    if not 1 <= n <= 4096 or x.dtype not in (ttnn.float32, ttnn.bfloat16) or any(
            tuple(v.shape) != (1, 1, n, 2304) or v.dtype != x.dtype or
            v.layout != ttnn.TILE_LAYOUT or v.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or v.device() != x.device() for v in taps):
        raise ValueError("Draft features must be 1..4096 FP32 or BF16 rows of tiled width 2304")
    dev = x.device()
    out = [ttnn.allocate_tensor_on_device(x.shape, ttnn.float32, x.layout, dev, ttnn.DRAM_MEMORY_CONFIG)
           for _ in range(4)]
    grid = dev.compute_with_storage_grid_size()
    jobs = ((n+31)//32)*72
    workers = min(jobs, grid.x*grid.y)
    coords, cores = row_major_workers(grid.x,workers,grouped=True)
    runs = [(c,i*jobs//workers,(i+1)*jobs//workers) for i,c in enumerate(coords)]
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en = True
    cfg.dst_full_sync_en = True
    cfg.math_approx_mode = False
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    modes = [ttnn.UnpackToDestMode.Default]*NUM_CBS
    if not narrow:
        modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)

    def kernel(file, config, constants, args):
        return ttnn.KernelDescriptor(kernel_source=kernel_path(__file__,file), core_ranges=cores, config=config,
                                     compile_time_args=constants, runtime_args=args,
                                     defines=[("TAPS_BF16", "1")] if narrow else [])

    def addresses(values):
        pointers = [t.buffer_address() for t in values]
        return [(c,[lo,hi,*pointers]) for c,lo,hi in runs]

    fmt = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    out_fmt = list(ttnn.TensorAccessorArgs(out[0]).get_compile_time_args())
    weights = [f32_bits(a) for row in coefficients for a in row]
    kernels = [
        kernel("read.cpp", ttnn.ReaderConfigDescriptor(), fmt, addresses(taps)),
        kernel("math.cpp", cfg, weights, [(c,[hi-lo]) for c,lo,hi in runs]),
        kernel("write.cpp", ttnn.WriterConfigDescriptor(), out_fmt, addresses(out))]
    cbs = []
    for index in (0, 2):
        page = 2048 if narrow and index == 0 else 4096
        dtype = x.dtype if index == 0 else ttnn.float32
        form = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)
        cbs.append(ttnn.CBDescriptor(core_ranges=cores, total_size=8*page, format_descriptors=[form]))
    ttnn.generic_op([*taps, *out], ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs))
    return out
