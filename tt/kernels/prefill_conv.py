"""FP32 four-tap convolution. BF16 input requires history widened from BF16, including on continuation."""
import os
import ttnn
from .worker_grid import kernel_path, row_major_workers
from .headrows import f32_bits, NUM_CBS
from .rownorm import _vector_unpack_mode


def convolve(x, weights, scale, dynamic=None, residual=None, history=None):
    _, _, rows, channels = x.shape
    if rows % 32 or channels % 32 or tuple(weights.shape) != (1, 1, 4, channels):
        raise ValueError("Four-tap static prefill requires whole row and channel tiles")
    if dynamic is not None and (channels != 1024 or tuple(dynamic.shape) != (1,1,rows,32)):
        raise ValueError("Expected eight 128-wide heads with four dynamic taps each")
    if residual is not None:
        assert dynamic is None and tuple(residual.shape)==tuple(x.shape) and residual.dtype==ttnn.float32
    if history is not None and (tuple(history.shape) != (1, 1, 3, channels) or history.dtype != ttnn.float32):
        raise ValueError("Expected three FP32 input rows in reverse chronological order")
    narrow=x.dtype == ttnn.bfloat16
    if narrow and dynamic is not None:
        raise ValueError("BF16 convolution is limited to the static path")
    device=x.device()
    out=ttnn.allocate_tensor_on_device(x.shape,ttnn.float32,ttnn.TILE_LAYOUT,device,ttnn.DRAM_MEMORY_CONFIG)
    row_tiles,columns=rows//32,channels//32
    grid=device.compute_with_storage_grid_size()
    jobs=row_tiles*columns
    count=min(grid.x*grid.y,jobs)
    coords, cores = row_major_workers(grid.x, count)
    intervals=[(c,i*jobs//count,(i+1)*jobs//count) for i,c in enumerate(coords)]
    def accessor(tensor):
        return list(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    # Shift the half-width rows in L1. DRAM and L1 endpoints of a
    # direct odd-lag transfer would have different offsets modulo 64.
    reuse = narrow or os.getenv("INKLING_REUSE_STENCIL") == "1"
    tap_mode = os.getenv("INKLING_COL_TAPS")
    column_taps = tap_mode == "1" or (tap_mode == "long" and rows >= 2048)
    fold = (dynamic is None and residual is not None and channels == 2304 and
            (grid.x, grid.y) == (11,10) and os.getenv("INKLING_CONV_FOLD") == "1")
    def kernel(file,config,constants,runtime):
        return ttnn.KernelDescriptor(kernel_source=kernel_path(__file__, file),
                  core_ranges=cores,config=config,compile_time_args=constants,runtime_args=runtime,
                  defines=[("INK_CONV_FOLD", str(int(fold))),("INK_NARROW_STATIC",str(int(narrow))),("INK_COL_TAPS",str(int(column_taps))),
                           ("INK_STENCIL_DMA",str(int(os.getenv("INKLING_STENCIL_DMA", "0")))),
                           ("TAP_CLEAR",str(int(os.getenv("INKLING_TAP_CLEAR") == "1")))] + ([("DYNAMIC_TAPS","1")] if dynamic is not None else [])+([("REUSE_STENCIL","1")] if reuse else [])+([("ADD_RESIDUAL","1")] if residual is not None else [])+([("HAS_HISTORY","1")] if history is not None else []))
    cfg=ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity=ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en=True
    cfg.math_approx_mode=False
    if narrow or fold: cfg.dst_full_sync_en=True
    modes=[ttnn.UnpackToDestMode.Default]*NUM_CBS
    modes[:2]=[ttnn.UnpackToDestMode.UnpackToDestFp32]*2
    if narrow: modes[0]=ttnn.UnpackToDestMode.Default
    if residual is not None: modes[7]=ttnn.UnpackToDestMode.UnpackToDestFp32
    if dynamic is not None: modes[5]=ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode=_vector_unpack_mode(ttnn)(modes)
    extra_args=[] if dynamic is None else accessor(dynamic)
    extra_addr=[] if dynamic is None else [dynamic.buffer_address()]
    if residual is not None:
        extra_args=accessor(residual);extra_addr=[residual.buffer_address()]
    if history is not None:
        extra_args += accessor(history)
        extra_addr.append(history.buffer_address())
    kernels=[
        kernel('read.cpp',ttnn.ReaderConfigDescriptor(),[row_tiles,columns]+accessor(x)+accessor(weights)+extra_args,
               [(c,[x.buffer_address(),weights.buffer_address(),start,end]+extra_addr) for c,start,end in intervals]),
        kernel('compute.cpp',cfg,[f32_bits(scale)],[(c,[end-start]) for c,start,end in intervals]),
        kernel('write.cpp',ttnn.WriterConfigDescriptor(),[row_tiles,columns]+accessor(out),
               [(c,[out.buffer_address(),start,end]) for c,start,end in intervals])]
    cbs=[]
    for index,pages in [(0,8),(1,4),(2,2),(3,1)]+([] if dynamic is None else [(4,1),(5,8)])+([(6,2)] if reuse else [])+([(7,2)] if residual is not None else []):
        size,dt=(2048,ttnn.bfloat16) if narrow and index in (0,6) else (4096,ttnn.float32)
        fmt=ttnn.CBFormatDescriptor(buffer_index=index,data_format=dt,page_size=size)
        cbs.append(ttnn.CBDescriptor(total_size=pages*size,core_ranges=cores,format_descriptors=[fmt]))
    ttnn.generic_op([x,weights,out]+([] if dynamic is None else [dynamic])+([] if residual is None else [residual])+([] if history is None else [history]),ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs))
    return out
