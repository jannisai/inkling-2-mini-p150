# SPDX-License-Identifier: MIT
"""RoPE on the DSpark Q/K tensors, shared FP32 phases for the two halves."""
from pathlib import Path
import ttnn
from .worker_grid import row_major_workers
from .headrows import NUM_CBS
from .rownorm import _vector_unpack_mode


def rotate(x, angles):
    """BF16 head vectors with duplicated 64-wide FP32 cosine and sine tables."""
    b, heads, n, d = x.shape
    if (b != 1 or heads not in (8, 24) or d != 128 or n < 1 or len(angles) != 2 or
            x.dtype != ttnn.bfloat16 or any(t.dtype != ttnn.float32 or tuple(t.shape) != (1, 1, n, d)
                                             for t in angles) or
            any(t.layout != ttnn.TILE_LAYOUT or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                for t in (x, *angles))):
        raise ValueError("Expected DSpark Q/K tiles and FP32 RoPE phases in DRAM")
    device = x.device()
    out = ttnn.allocate_tensor_on_device(x.shape, x.dtype, x.layout, device, ttnn.DRAM_MEMORY_CONFIG)
    grid = device.compute_with_storage_grid_size()
    pairs = 2 * ((n+31)//32)
    jobs = heads * pairs
    count = min(jobs, grid.x * grid.y)
    coords, cores = row_major_workers(grid.x, count, grouped=True)
    runs = [(c, i*jobs//count, (i+1)*jobs//count) for i,c in enumerate(coords)]
    root = Path(__file__).with_suffix("")
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en = True
    # Six FP32 tiles exceed one half of Dest, including when a worker has a second job.
    cfg.dst_full_sync_en = True
    cfg.math_approx_mode = False
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
    modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)

    def kernel(name, engine, ct, rt):
        return ttnn.KernelDescriptor(kernel_source=str(root/name), core_ranges=cores, config=engine,
                                     compile_time_args=ct, runtime_args=rt, defines=[])
    def args(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    ptrs = [t.buffer_address() for t in (x,*angles)]
    kernels = [
        kernel("read.cpp", ttnn.ReaderConfigDescriptor(), [pairs, *args(x), *args(angles[0])],
               [(c, [lo, hi, *ptrs]) for c,lo,hi in runs]),
        kernel("math.cpp", cfg, [], [(c, [hi-lo]) for c,lo,hi in runs]),
        kernel("write.cpp", ttnn.WriterConfigDescriptor(), args(out),
               [(c, [lo, hi, out.buffer_address()]) for c,lo,hi in runs])]
    cbs = []
    for i, dt, size in [(0,x.dtype,2048),(1,ttnn.float32,4096),(2,x.dtype,2048)]:
        fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=size)
        cbs.append(ttnn.CBDescriptor(core_ranges=cores, total_size=4*size, format_descriptors=[fmt]))
    ttnn.generic_op([x,*angles,out], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
    return out
