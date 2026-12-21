# SPDX-License-Identifier: MIT
"""Gather a BF16 sliding K/V pair into a bounded SRAM window, including the sink."""
import os
from pathlib import Path

import ttnn


def unpack_ring(pair, page):
    """Read the previous 16 pages in head-major order at any ring origin.

    With BFP8, taking two wrapping slices otherwise builds new TTNN programs
    mid-request. A pooled server must release its decode traces if that changes
    the live allocation set. Keep both the program shape and the guard stable.
    """
    if not (len(pair) == 2 and 0 <= page < 17):
        raise ValueError("Expected a complete 17-page sliding cache")
    dev = pair[0].device()
    grid = dev.compute_with_storage_grid_size()
    if (grid.x, grid.y) != (11, 10) or any(
        tuple(t.shape) != (17, 8, 64, 128)
        or t.layout != ttnn.TILE_LAYOUT
        or t.dtype != ttnn.bfloat8_b
        or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        for t in pair
    ):
        raise ValueError("Expected the compact BFP8 ring on a P150")
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9))])
    source = str(Path(__file__).with_suffix("") / "unpack.cpp")
    outputs, kernels, cbs = [], [], []
    for i, cfg in enumerate((ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())):
        src = pair[i]
        dst = ttnn.empty((1, 8, 1024, 128), dtype=src.dtype, layout=ttnn.TILE_LAYOUT,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG, device=dev)
        outputs.append(dst)
        ct = [grid.x, grid.x * grid.y, i, *ttnn.TensorAccessorArgs(src).get_compile_time_args(),
              *ttnn.TensorAccessorArgs(dst).get_compile_time_args()]
        kernels.append(ttnn.KernelDescriptor(kernel_source=source, core_ranges=cores, config=cfg,
                                             compile_time_args=ct,
                                             common_runtime_args=[src.buffer_address(), dst.buffer_address(), page]))
        fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=src.dtype, page_size=1088)
        cbs.append(ttnn.CBDescriptor(total_size=10 * 1088, core_ranges=cores, format_descriptors=[fmt]))
    ttnn.generic_op([*pair, *outputs], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
    return [ttnn.typecast(t, ttnn.bfloat16) for t in outputs]


def stage(k, v, zero, previous, first, stop, *, ring_page=None):
    dev = k.device()
    grid = dev.compute_with_storage_grid_size()
    n = k.shape[-2]
    lo = max(0, first-1024)
    if ring_page is not None:
        if (not 0 <= ring_page < 17 or len(previous) != 2 or first
                or any(tuple(t.shape) != (17, 8, 64, 128) for t in previous)):
            raise ValueError("Expected one complete sliding window in a 17-page ring")
        extra = 1024
    else:
        extra = int(previous[0].shape[-2]) if previous else 0
    if ((grid.x, grid.y) != (11, 10) or (first and previous)
            or first not in (0, 4096) or n not in (128, 512, 1024, 1536, 2048, 3072, 4096, 4224, 8192)
            or stop > n or stop - first != min(n-first, 4096) or extra > 1024 or extra % 128):
        raise ValueError("Expected a measured K/V window on a P150")
    if any((t.layout != ttnn.TILE_LAYOUT or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or t.dtype != ttnn.bfloat16 or tuple(t.shape)[-3:] != (8, height, 128))
           for t, height in [(k,n), (v,n), (zero,128)] + [(p,64 if ring_page is not None else extra) for p in previous]):
        raise ValueError("Expected tiled BF16 keys and values in interleaved DRAM")
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0,0),ttnn.CoreCoord(10,9))])
    shape = ttnn.Shape((1,8,128+extra+stop-lo,128))
    outputs = [ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                              dev, ttnn.L1_MEMORY_CONFIG) for _ in range(2)]
    source = str(Path(__file__).with_suffix("") / "transfer.cpp")
    def args(t):
        return ttnn.TensorAccessorArgs(t).get_compile_time_args()
    constants = [n//8,extra//8,(stop-lo)//8,lo//8,*args(k),*args(outputs[0])]
    kernels = []
    for i, (x,config) in enumerate(((k,ttnn.ReaderConfigDescriptor()),(v,ttnn.WriterConfigDescriptor()))):
        common = [t.buffer_address() for t in (x,previous[i] if extra else x,zero,outputs[i])]
        defines = []
        if ring_page is not None:
            common.append(ring_page)
            defines.append(("INK_RING_SOURCE","1"))
        kernels.append(ttnn.KernelDescriptor(kernel_source=source,core_ranges=cores,config=config,
                                             compile_time_args=constants,common_runtime_args=common,defines=defines))
    ttnn.generic_op([k,v,*previous,zero,*outputs],ttnn.ProgramDescriptor(kernels=kernels, cbs=[]))
    return outputs


def pipeline(k, v, zero, previous, first, stop, *, ring_page=None):
    """Gather a 4K or smaller attention operand into BF16 L1 tiles.

    Convert current FP32 rows exactly once, with the same rounding as the
    standalone cast. Read a previous BFP8 ring directly if present. The
    second part of a split uses the last 1024 rows from the current input.
    """
    from .rownorm import _vector_unpack_mode

    dev = k.device()
    grid = dev.compute_with_storage_grid_size()
    n = k.shape[-2]
    lo = max(0, first - 1024)
    if ((grid.x, grid.y) != (11, 10) or (first and previous)
            or first not in (0, 4096) or n not in (128, 512, 1024, 1536, 2048, 3072, 4096, 4224, 8192)
            or stop > n or stop - first != min(n - first, 4096) or stop <= first):
        raise ValueError("Bad pipeline extent or worker grid")
    if previous:
        if len(previous) != 2 or ring_page is None or not 0 <= ring_page < 17:
            raise ValueError("Expected two BFP8 rings and a chronological origin")
    elif ring_page is not None:
        raise ValueError("Unexpected origin")
    operands = [k, v, zero, *previous]
    formats = [(ttnn.float32, (1, 8, n, 128))] * 2 + [(ttnn.bfloat16, (1, 8, 128, 128))]
    formats += [(ttnn.bfloat8_b, (17, 8, 64, 128))] * len(previous)
    for t, (dtype, shape) in zip(operands, formats, strict=True):
        if (t.dtype != dtype or t.layout != ttnn.TILE_LAYOUT or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                or (tuple(t.shape) != shape and not (dtype == ttnn.float32 and tuple(t.shape) == shape[1:]))
                or t.device() != dev):
            raise ValueError(f"Bad pipeline operand {t.shape} {t.dtype}")
    # There are four columns of tiles per head. The pair is divided
    # over all 110 workers in groups of four tiles, including padding.
    prior = 128 if previous else 0
    live = (stop - lo) // 8
    shape = ttnn.Shape((1, 8, 8 * (16 + prior + live), 128))
    out = [ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                          dev, ttnn.L1_MEMORY_CONFIG) for _ in range(2)]

    def groups(tiles):
        return (16 * tiles + 439) // 440

    def access(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9))])
    src = Path(__file__).with_suffix("")

    def kernel(op, cfg, compile_time, common):
        return ttnn.KernelDescriptor(kernel_source=str(src / ("pipe_" + op + ".cpp")),
                 config=cfg, compile_time_args=compile_time, common_runtime_args=common, core_ranges=cores)

    def cb(i, dtype, size, count):
        fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=size)
        return ttnn.CBDescriptor(total_size=size * count, core_ranges=cores, format_descriptors=[fmt])

    cbs = [cb(0, ttnn.float32, 4096, 12), cb(1, ttnn.bfloat8_b, 1088, 8),
           cb(2, ttnn.bfloat16, 2048, 2), cb(16, ttnn.bfloat16, 2048, 8)]
    math = ttnn.ComputeConfigDescriptor()
    # A default unpack can lose the low mantissa bits before the RNE cast.
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    math.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)
    math.fp32_dest_acc_en = True
    math.math_approx_mode = False
    math.math_fidelity = ttnn.MathFidelity.HiFi4
    reader = [x.buffer_address() for x in (k, v, *(previous or [k, v]))] + [ring_page or 0]
    writer = [x.buffer_address() for x in (*out, zero)]
    kernels = [kernel("read", ttnn.ReaderConfigDescriptor(), [11, 110, n // 8, lo // 8, live, prior, *access(k)], reader),
               kernel("math", math, [groups(live), groups(prior)], []),
               kernel("write", ttnn.WriterConfigDescriptor(), [11, 110, live, prior, *access(zero), *access(out[0])], writer)]
    ttnn.generic_op([*operands, *out], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
    return out


def store(k, v, kc, vc, start, crop):
    """Copy the last live pages without slicing off the inactive prefix.

    The complete last page is replaced, including the padding after its
    last token. Return False to retain stock conversion on other formats.
    """
    if (k.dtype == ttnn.float32 and kc.dtype == ttnn.bfloat8_b
            and os.getenv("INKLING_BFP8_RING_STORE") == "1"):
        from .commit_ring import commit
        return commit(k, v, kc, vc, start, crop)
    if crop is None or start % 64:
        return False
    n = k.shape[-2]
    if (n % 64 or n <= 17*64 or k.shape != v.shape or tuple(k.shape) != (1,8,n,128)
            or tuple(kc.shape) != (17,8,64,128) or kc.shape != vc.shape
            or any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT
                   or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG for t in (k,v,kc,vc))):
        return False
    grid = k.device().compute_with_storage_grid_size()
    if (grid.x,grid.y) != (11,10):
        return False
    lo, stop = crop
    if not (0 <= lo < stop <= n and stop-lo <= 17*64 and not (lo%64 or stop%64)):
        raise ValueError("Unexpected sliding cache commit range")
    # All inputs are independent interleaved allocations. The complete
    # source has n/8 tiles per head, 8 tiles per 64-token page.
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0,0),ttnn.CoreCoord(10,9))])
    source = str(Path(__file__).with_suffix("")/"store.cpp")
    kernels, cbs = [], []
    pages = (stop-lo)//64
    args = lambda x: ttnn.TensorAccessorArgs(x).get_compile_time_args()
    for i, (x, dst, cfg) in enumerate(((k,kc,ttnn.ReaderConfigDescriptor()),
                                        (v,vc,ttnn.WriterConfigDescriptor()))):
        ct = [grid.x,grid.x*grid.y,n//8,i,*args(x),*args(dst)]
        common = [x.buffer_address(),dst.buffer_address(),lo//64,pages,((start+lo)//64)%17]
        kernels.append(ttnn.KernelDescriptor(kernel_source=source,core_ranges=cores,config=cfg,
                                             compile_time_args=ct,common_runtime_args=common))
        fmt = ttnn.CBFormatDescriptor(buffer_index=i,data_format=ttnn.bfloat16,page_size=2048)
        cbs.append(ttnn.CBDescriptor(total_size=10*2048,core_ranges=cores,format_descriptors=[fmt]))
    ttnn.generic_op([k,v,kc,vc],ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs))
    return True
