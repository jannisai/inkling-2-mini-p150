"""Run our FP32 decode head reduction on successive prefill tokens across the grid."""

import os
import ttnn
from .worker_grid import kernel_path, row_major_workers
from . import headrows
from .rownorm import _vector_unpack_mode


def normalized(source, scale, heads, width, threshold, offset=0, epsilon=1e-6, *, bf16_gain=None, bf16=False, stencil=None):
    tokens = source.shape[-2]
    narrow = source.dtype == ttnn.bfloat16
    assert tokens%32==0 and width in (16,128) and (narrow or source.dtype==ttnn.float32)
    if narrow and (stencil is not None or scale is None or os.getenv("INKLING_REGISTER_HEADS") != "1"):
        raise ValueError("BF16 prompt heads require a weighted register reduction")
    assert source.shape[-1] >= 32*offset+heads*width
    device = source.device()
    tiles = (width+31)//32
    jobs = heads*tokens//32
    output_dtype = ttnn.bfloat16 if bf16 or bf16_gain is not None else ttnn.float32
    out = ttnn.allocate_tensor_on_device(ttnn.Shape((heads,tokens,tiles*32)),output_dtype,ttnn.TILE_LAYOUT,
                                         device,ttnn.DRAM_MEMORY_CONFIG)
    grid = device.compute_with_storage_grid_size()
    workers = min(jobs, grid.x * grid.y)
    pin = stencil is not None and workers >= heads
    if pin:
        # No worker crosses heads. The four tap rows stay in the same
        # SRAM pages from the first tile until the whole interval drains.
        lanes = workers // heads
        workers = lanes * heads
    coordinates, cores = row_major_workers(grid.x, workers)
    intervals = [(c, i*jobs//workers, (i+1)*jobs//workers) for i, c in enumerate(coordinates)]

    def transfer(tensor, config, defines):
        return ttnn.KernelDescriptor(kernel_source=kernel_path(__file__, "../prefill_heads/transfer.cpp"),
            core_ranges=cores, config=config, defines=defines,
            compile_time_args=[tiles, *ttnn.TensorAccessorArgs(tensor).get_compile_time_args()],
            runtime_args=[(c, [tensor.buffer_address(), start, end]) for c, start, end in intervals])

    keep = os.getenv("INKLING_REGISTER_HEADS") == "1"
    compute = ttnn.ComputeConfigDescriptor()
    if keep:
        compute.dst_full_sync_en = True
    compute.math_fidelity = ttnn.MathFidelity.HiFi4
    compute.math_approx_mode = False
    compute.fp32_dest_acc_en = True
    modes = [ttnn.UnpackToDestMode.Default] * headrows.NUM_CBS
    for index in (headrows.CB_X, headrows.CB_W, headrows.CB_Y, headrows.CB_STAT):
        modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if narrow:
        modes[headrows.CB_X] = ttnn.UnpackToDestMode.Default
    compute.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)
    flags = [("HEADROWS_PREFILL", "1")]
    if narrow:
        flags.append(("HEADROWS_NARROW", "1"))
    if stencil is not None:
        if (not keep or scale is not None or width != 128 or offset < 0
                or source.shape[-1] % 32 or source.shape[-1] < offset * 32 + heads * width):
            raise ValueError("Static K/V heads require 128-wide unweighted heads and full FP32 Dest")
        weights, factor, previous = stencil
        flags.append(("HEADROWS_STENCIL", str(headrows.f32_bits(factor)) + "u"))
        if pin:
            flags.append(("HEADROWS_PIN", "1"))
    if bf16:
        flags.append(("HEADROWS_BF16_CAST", "1"))
    if keep:
        flags.append(("HEADROWS_KEEP", "1"))
    if bf16_gain is not None:
        flags.append(("HEADROWS_GAIN", str(headrows.f32_bits(bf16_gain)) + "u"))
    if scale is not None:
        flags.append(("HEADROWS_HAS_W", "1"))
    kernel = ttnn.KernelDescriptor(kernel_source=kernel_path(__file__, "../headrows/compute.cpp"),
        core_ranges=cores, config=compute, defines=flags,
        compile_time_args=[*range(7), 32, tiles*32, 0, int(threshold is None),
                           headrows.f32_bits(1/width if threshold is None else threshold), headrows.f32_bits(epsilon)],
        runtime_args=[(c, [end-start]) for c, start, end in intervals])
    buffers = []
    shape = ((0,2*tiles),(1,tiles),(4,tiles),(5,1),(6,2*tiles),(7,tiles))
    if stencil is not None:
        shape = ((0,32),(1,16),(2,4),(3,8),(6,8))
    for index, pages in shape:
        dt = output_dtype if index == 6 else source.dtype if index == 0 else ttnn.float32
        size = 2048 if dt == ttnn.bfloat16 else 4096
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dt, page_size=size)
        buffers.append(ttnn.CBDescriptor(total_size=pages*size, core_ranges=cores, format_descriptors=[fmt]))
    if stencil is not None:
        inputs = [source, weights] + ([previous] if previous is not None else [])
        constants = [tokens//32, source.shape[-1]//32]
        for tensor in inputs:
            constants.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
        reader = ttnn.KernelDescriptor(
            kernel_source=kernel_path(__file__, "stencil.cpp"), core_ranges=cores,
            config=ttnn.ReaderConfigDescriptor(), compile_time_args=constants,
            defines=[("INK_STENCIL_START", str(offset))]
                    + ([("INK_HEAD_HISTORY","1")] if previous is not None else [])
                    + ([("HEADROWS_PIN","1")] if pin else []),
            runtime_args=[(c, [source.buffer_address(), weights.buffer_address(), start, end]
                           + ([previous.buffer_address()] if previous is not None else []))
                          for c, start, end in intervals])
    else:
        inputs = [source] if scale is None else [source,scale]
        reader = ttnn.KernelDescriptor(kernel_source=kernel_path(__file__, "read.cpp"),core_ranges=cores,
            config=ttnn.ReaderConfigDescriptor(),defines=([("FLAT_WEIGHT","1")] if scale is not None else []) + ([("FLAT_BF16","1")] if narrow else []),
            compile_time_args=[tokens//32,source.shape[-1]//32,width,
            *ttnn.TensorAccessorArgs(source).get_compile_time_args()]+([] if scale is None else list(ttnn.TensorAccessorArgs(scale).get_compile_time_args())),
            runtime_args=[(c,[source.buffer_address(),scale.buffer_address() if scale is not None else 0,start,end,offset]) for c,start,end in intervals])
    kernels = [reader, kernel,
               transfer(out, ttnn.WriterConfigDescriptor(), [("HEADROWS_WRITE", "1"), ("HEADROWS_OUTPUT_BYTES", "2048" if output_dtype == ttnn.bfloat16 else "4096")])]
    ttnn.generic_op([*inputs, out], ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers))
    return out


def join_heads(x):
    """Return [1,1,tokens,heads*width] from [heads,tokens,width] using a tile permutation."""
    heads, tokens, width = x.shape
    if (x.dtype != ttnn.float32 or x.layout != ttnn.TILE_LAYOUT or x.is_sharded()
            or tokens % 32 or width != 128):
        raise ValueError("Expected interleaved FP32 attention tiles and 128-wide heads")
    device = x.device()
    out = ttnn.allocate_tensor_on_device((1, 1, tokens, heads*width), ttnn.float32, ttnn.TILE_LAYOUT,
                                         device, ttnn.DRAM_MEMORY_CONFIG)
    grid = device.compute_with_storage_grid_size()
    jobs = heads * (tokens // 32)
    count = min(jobs, grid.x * grid.y)
    coords, cores = row_major_workers(grid.x, count)
    args = [(c, [x.buffer_address(), out.buffer_address(), i*jobs//count, (i+1)*jobs//count])
            for i, c in enumerate(coords)]
    ct = [tokens//32, heads, width//32]
    for tensor in (x, out):
        ct.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    kernel = ttnn.KernelDescriptor(kernel_source=kernel_path(__file__, "join.cpp"), core_ranges=cores,
                                   config=ttnn.ReaderConfigDescriptor(), compile_time_args=ct, runtime_args=args)
    page = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=4096)
    scratch = ttnn.CBDescriptor(total_size=4096 * (width//32), core_ranges=cores, format_descriptors=[page])
    ttnn.generic_op([x, out], ttnn.ProgramDescriptor(kernels=[kernel], cbs=[scratch]))
    return out
