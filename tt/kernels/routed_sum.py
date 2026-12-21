"""One pass over packed expert rows to restore token order and sum the eight slots."""
import os
import ttnn
from .worker_grid import prompt_kernels, kernel_path, row_major_workers


def combine(projected,dest,gains,tokens,*,raw_pages=False):
    width=projected.shape[-1]
    tiles=(width+1023)//1024
    assert 1<=tiles<=3 and width%32==0 and tokens%32==0
    source=projected if raw_pages else ttnn.reshape(ttnn.to_layout(projected,ttnn.ROW_MAJOR_LAYOUT),(-1,width))
    device=source.device()
    mode=os.getenv("INKLING_PROMPT_SUM_TILES","0")
    if (mode=="1" or (mode=="long" and tokens>=512)) and width==2304:
        return tiled_sum(source,dest,gains,tokens,raw_pages)
    out=ttnn.allocate_tensor_on_device(ttnn.Shape((tokens,width)),ttnn.bfloat16,ttnn.ROW_MAJOR_LAYOUT,device,ttnn.DRAM_MEMORY_CONFIG)
    grid=device.compute_with_storage_grid_size()
    count=min(tokens,grid.x*grid.y)
    coords, cores = row_major_workers(grid.x, count)
    runs=[(c,i*tokens//count,(i+1)*tokens//count) for i,c in enumerate(coords)]
    def kernel(file,config,constants,runtime):
        return ttnn.KernelDescriptor(kernel_source=kernel_path(__file__, file),core_ranges=cores,config=config,
                                     defines=[("INK_RAW_PAGES",str(int(raw_pages)))],compile_time_args=constants,runtime_args=runtime)
    ct=[tokens,width]
    for x in (source,dest,gains):ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    addr=[x.buffer_address() for x in (source,dest,gains)]
    cfg=ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en=True
    cfg.math_approx_mode=False
    cfg.math_fidelity=ttnn.MathFidelity.HiFi4
    kernels=[kernel('read.cpp',ttnn.ReaderConfigDescriptor(),ct,[(c,addr+[a,b]) for c,a,b in runs]),
             kernel('compute.cpp',cfg,[tiles],[(c,[b-a]) for c,a,b in runs]),
             kernel('write.cpp',ttnn.WriterConfigDescriptor(),[width,*ttnn.TensorAccessorArgs(out).get_compile_time_args()],
                    [(c,[out.buffer_address(),a,b]) for c,a,b in runs])]
    cbs=[]
    for idx,pages,size,dt in ((0,8*tiles,2048,ttnn.bfloat16),(1,1,4096,ttnn.uint32),(2,2*tiles,2048,ttnn.bfloat16),
                              (3,1,256,ttnn.uint32),(4,1,1024,ttnn.uint32)):
        fmt=ttnn.CBFormatDescriptor(buffer_index=idx,data_format=dt,page_size=size)
        cbs.append(ttnn.CBDescriptor(total_size=pages*size,core_ranges=cores,format_descriptors=[fmt]))
    ttnn.generic_op([source,dest,gains,out],ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs))
    return ttnn.reshape(ttnn.to_layout(out,ttnn.TILE_LAYOUT),(1,1,tokens,width))


def tiled_sum(source,dest,gains,tokens,raw_pages,*,stripe=0):
    """Fuse the eight-term restore and final tilize, 32 tokens x 768 columns at a time."""
    extra = []
    if stripe:
        source, fast, *extra = source
        if extra and (len(extra) != 3 or stripe != 4 or tokens != 8192
                      or any(tuple(t.shape) != tuple(source.shape) or t.dtype != source.dtype
                             or t.layout != source.layout or t.memory_config() != source.memory_config()
                             for t in extra)):
            raise ValueError("Mismatched expert row spans")
        if (raw_pages or fast.shape[-1] != 2304 or source.shape[-1] != 2304
                or fast.shape[0] != -(-(fast.shape[0] + (1 + len(extra)) * source.shape[0]) // stripe)):
            raise ValueError("Invalid split expert row geometry")
    device=source.device()
    # Keep the combined row on chip until its convolution and history update.
    # Restrict this to the interleaved partial layouts with known space left.
    local = (os.getenv("INKLING_SUM_LOCAL") == "1" and not raw_pages
             and (stripe or source.memory_config().buffer_type == ttnn.BufferType.L1)
             and os.getenv("INKLING_SHORT_EXPERT_INPUT") == "1"
             and tokens in (512, 1024, 2048, 4096, 4224, 8192)
             and int(os.getenv("INKLING_PROMPT_SUM_CHUNK", "1")) <= 2)
    out=ttnn.allocate_tensor_on_device(ttnn.Shape((1,1,tokens,2304)),ttnn.bfloat16,ttnn.TILE_LAYOUT,
                                       device,ttnn.L1_MEMORY_CONFIG if local else ttnn.DRAM_MEMORY_CONFIG)
    jobs=tokens//32*3
    grid=device.compute_with_storage_grid_size()
    workers=min(grid.x*grid.y,jobs)
    coords,cores=row_major_workers(grid.x,workers,grouped=True)
    ranges=[(c,i*jobs//workers,(i+1)*jobs//workers) for i,c in enumerate(coords)]
    def kernel(file,cfg,constants,runtime):
        return prompt_kernels(tokens, "sum", kernel_source=kernel_path(__file__,file),core_ranges=cores,config=cfg,
                                     defines=[("INK_RAW_PAGES",str(int(raw_pages)))] +
                                             ([("INK_STRIPE_ROWS",str(stripe))] if stripe else []) +
                                             ([("INK_DOWN_SPAN",str(source.shape[0]))] if extra else []),
                                     compile_time_args=constants,runtime_args=runtime)
    cfg=ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en=True
    cfg.math_approx_mode=False
    cfg.math_fidelity=ttnn.MathFidelity.HiFi4
    chunk=int(os.getenv("INKLING_PROMPT_SUM_CHUNK","1"))
    if chunk not in (1,2,4,8,16):
        raise ValueError("Expected 1, 2, 4, 8 or 16 routed tokens per read group")
    inputs=[source,dest,gains] + ([fast] if stripe else []) + extra
    addrs=[x.buffer_address() for x in inputs]
    def access(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    kernels=[
        *kernel("panel_read.cpp",ttnn.ReaderConfigDescriptor(),
               [tokens,chunk,*access(source),*access(dest),*access(gains)] + (access(fast) if stripe else []),
               [(c,[*addrs[:3],lo,hi,*addrs[3:]]) for c,lo,hi in ranges]),
        *kernel("panel_math.cpp",cfg,[chunk],[(c,[hi-lo]) for c,lo,hi in ranges]),
        *kernel("panel_write.cpp",ttnn.WriterConfigDescriptor(),access(out),
               [(c,[out.buffer_address(),lo,hi]) for c,lo,hi in ranges])]
    cbs=[]
    for i,pages,size,dt in ((0,2*8*chunk,2048,ttnn.bfloat16),(1,2,4096,ttnn.uint32),
                            (2,64,2048,ttnn.bfloat16),(3,1,1024,ttnn.uint32),
                            (4,1,1024,ttnn.uint32),(5,32,2048,ttnn.bfloat16)):
        fmt=ttnn.CBFormatDescriptor(buffer_index=i,data_format=dt,page_size=size)
        cbs.append(ttnn.CBDescriptor(total_size=pages*size,core_ranges=cores,format_descriptors=[fmt]))
    ttnn.generic_op([*inputs,out],ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs))
    return out
