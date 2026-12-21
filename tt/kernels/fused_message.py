# SPDX-License-Identifier: MIT
"""A 32-token slice owns both inputs until the final weighted normalization."""
import ttnn

from .headrows import NUM_CBS, f32_bits
from .rownorm import _vector_unpack_mode
from .worker_grid import kernel_path, row_major_workers, row_worker_count, share_workers


def project(h, m, down, forget, message, scale, ck, *, in_l1=True, workers=None, recycle=False, share=0, pair=False):
    dev = h.device()
    n = h.shape[-2]
    if (not n or n % 32 or tuple(h.shape) != (1, 1, n, 2304) or tuple(m.shape) != tuple(h.shape)
            or tuple(down.shape)[-2:] != (4608, 64)
            or tuple(forget.shape) != (1, 1, 64, 2304) or tuple(message.shape) != tuple(forget.shape)
            or tuple(scale.shape) != (1, 1, 32, 384)
            or any(t.dtype != ttnn.float32 for t in (h, scale)) or m.dtype not in (ttnn.float32, ttnn.bfloat16)
            or any(t.dtype != ttnn.bfloat16 for t in (down, forget, message))
            or any(t.layout != ttnn.TILE_LAYOUT or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                   for t in (h, m, down, forget, message, scale))):
        raise ValueError("Expected FP32 residual, FP32 or BF16 message, rank-64 BF16 weights and a packed FP32 scale")
    compact = m.dtype == ttnn.bfloat16
    if compact and recycle:
        raise ValueError("The FP32 blend needs a full-width scratch row")
    if share not in (0, 1, 2) or (share and (in_l1 or recycle)):
        raise ValueError("Shared stripes need original DRAM weights and in-order input release")
    if in_l1:
        # Distribute the shared projection weights once. Each worker keeps the
        # controller, streams the two output panels and never rereads either row.
        down, forget, message = [ttnn.to_memory_config(t, ttnn.L1_MEMORY_CONFIG) for t in (down, forget, message)]
    out = ttnn.allocate_tensor_on_device(h.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    grid = dev.compute_with_storage_grid_size()
    jobs = n // 32
    count = min(jobs, workers or row_worker_count(jobs, grid.x * grid.y))
    if share:
        # 12 peers keep exactly six columns of both rank-64 expansions each.
        count = min((count+11)//12, grid.x*grid.y//12)*12
        if count == 0:
            raise ValueError("A stripe group needs twelve workers")
    coords, cores = row_major_workers(grid.x, count)
    links, sync = share_workers(dev, coords, cores, 12 if share else 0)
    runs = [(c, [i * jobs // count, (i+1) * jobs // count, *links[i]]) for i, c in enumerate(coords)]
    args = [h, m, down, forget, message, scale]

    def kernel(src, config, tensors, constants=()):
        ct = [*constants, *(v for x in tensors for v in ttnn.TensorAccessorArgs(x).get_compile_time_args())]
        return ttnn.KernelDescriptor(kernel_source=kernel_path(__file__, src), config=config, core_ranges=cores,
                                     compile_time_args=ct, runtime_args=runs,
                                     common_runtime_args=[t.buffer_address() for t in tensors],
                                     defines=[("RMS_TRIPLES", "1"), ("RECYCLE_ROW", str(int(recycle))),
                                              ("SHARED_GATES", str(share)), ("PAIR_GATES", str(int(pair))),
                                              ("COMPACT_INPUT", str(int(compact)))])

    cfg = ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    cfg.math_fidelity = ck.math_fidelity
    cfg.dst_full_sync_en = True
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
    for i in (3, 4, 7, 9, 10, 11):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if compact:
        modes[11] = ttnn.UnpackToDestMode.Default
    cfg.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)
    program = [kernel("read.cpp", ttnn.ReaderConfigDescriptor(), args),
               kernel("compute.cpp", cfg, [], [f32_bits(1/2304), f32_bits(1e-6)]),
               kernel("write.cpp", ttnn.WriterConfigDescriptor(), [out, down, forget, message] if share else [out])]
    buffers = []

    def cb(indices, pages, size=4096):
        formats = [ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16 if size == 2048 else ttnn.float32,
                                            page_size=size) for i in indices]
        buffers.append(ttnn.CBDescriptor(total_size=pages * size, core_ranges=cores, format_descriptors=formats))

    # 0 and 6 feed the controller. Views 10 and 11 unpack the same tiles
    # for the blend. Recycling puts the blend over m, letting the input reader
    # refill each consumed strip of h with the next 32 tokens.
    cb([0, 10] if recycle else [0, 10, 7], 72)
    cb([6, 11, 7] if recycle else [6, 11], 72, 2048 if compact else 4096)
    cb([1], 288, 2048)
    cb([2], 12, 2048)
    cb([3], 1)
    cb([4], 2)
    cb([5], 2)
    cb([8], 48, 2048)
    cb([9], 12)
    if share:
        cb([12], 24, 2048)
    ttnn.generic_op([*args, out], ttnn.ProgramDescriptor(kernels=program, cbs=buffers, semaphores=sync))
    return out
