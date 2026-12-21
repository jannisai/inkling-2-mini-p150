"""Normalize both message inputs and project their concatenation to rank 64."""
import os
import ttnn
from .worker_grid import prompt_kernels, kernel_path, row_major_workers, row_worker_count, share_workers, panel_fan
from models.demos.inkling.tt.kernels.headrows import NUM_CBS,f32_bits
from models.demos.inkling.tt.kernels.rownorm import _vector_unpack_mode

def controller(hidden,message,weight,eps,ck):
    rows,width=tuple(hidden.shape)[-2:]
    assert tuple(hidden.shape)==tuple(message.shape) and width==2304 and rows%32==0
    assert tuple(weight.shape)[-2:]==(2*width,64)
    device=hidden.device()
    out=ttnn.allocate_tensor_on_device(ttnn.Shape((1,1,rows,64)),ttnn.float32,ttnn.TILE_LAYOUT,device,ttnn.DRAM_MEMORY_CONFIG)
    rt,cols=rows//32,width//32
    grid=device.compute_with_storage_grid_size()
    resident = weight.dtype == ttnn.bfloat16
    ranks=2 if resident or (rows>=2048 and os.getenv("INKLING_PAIR_RMS")=="1") else 1
    jobs=rt*2//ranks
    count=row_worker_count(jobs,grid.x*grid.y)
    coords, cores = row_major_workers(grid.x, count)
    runs=[(c,i*jobs//count,(i+1)*jobs//count) for i,c in enumerate(coords)]
    fan = panel_fan("INKLING_CTRL_FAN", rows) if resident else 0
    args, semaphores = share_workers(device, coords, cores, fan)
    flags = [("SHARE_PANEL", str(fan))] if semaphores else []
    # Let the second data mover distribute weights while the first
    # reads states. The math thread needs weights only after RMS.
    issue = (bool(semaphores) and rows in (2048, 3072, 4096, 4224, 8192)
             and (grid.x, grid.y) == (11, 10) and os.getenv("INKLING_PANEL_OVERLAP") == "1")
    if issue:
        flags.append(("WRITER_PANEL", "1"))
    if os.getenv("INKLING_CTRL_TRIPLES") == "1":
        flags.append(("RMS_TRIPLES", "1"))
    if resident and cols == 72 and os.getenv("INKLING_CTRL_TRIPLES") == "1":
        plan = int(os.getenv("INKLING_CTRL_PIPE", "0"))
        if plan != 0:
            if plan not in (6, 9, 12, 18, 24, 36, 72):
                raise ValueError("Unsupported row partition")
            flags.extend([("RMS_STRIPE", str(plan)), ("RMS_DEST", "1")])
    def kernel(f,cfg,ct,ra):
        return prompt_kernels(rows, "controller", kernel_source=kernel_path(__file__, f),core_ranges=cores,config=cfg,
                                     defines=[*flags,("RANK_TILES",str(ranks)),("INK_RESIDENT",str(int(resident)))],compile_time_args=ct,runtime_args=ra)
    arg=lambda t:list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    cfg=ttnn.ComputeConfigDescriptor();cfg.math_fidelity=ck.math_fidelity;cfg.math_approx_mode=False;cfg.fp32_dest_acc_en=True
    modes=[ttnn.UnpackToDestMode.Default]*NUM_CBS
    for i in (3,4,5):modes[i]=ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode=_vector_unpack_mode(ttnn)(modes)
    inputs=[hidden,message,weight]
    params=[cols]
    for x in inputs:params.extend(arg(x))
    addrs=[x.buffer_address() for x in inputs]
    kernels=[*kernel('read.cpp',ttnn.ReaderConfigDescriptor(),params,[(c,[a,b,*addrs,*peers]) for (c,a,b),peers in zip(runs,args,strict=True)]),
             *kernel('compute.cpp',cfg,[cols,f32_bits(1/width),f32_bits(eps)],[(c,[b-a]) for c,a,b in runs]),
             *kernel('write.cpp',ttnn.WriterConfigDescriptor(),arg(out)+([cols]+arg(weight) if issue else []),
                    [(c,[a*ranks,b*ranks,out.buffer_address()]+([weight.buffer_address(),*peers] if issue else []))
                     for (c,a,b),peers in zip(runs,args,strict=True)])]
    buffers=[]
    live = hidden.memory_config() == ttnn.L1_MEMORY_CONFIG
    input_tiles = cols if live and rows > 2048 else 2*cols
    for i,pages in ((0,input_tiles),(1,(2*cols if resident else 16)*ranks),(2,2*ranks),(3,1),(4,ranks),(5,ranks)):
        size=2048 if i==1 and resident else 4096
        fmt=ttnn.CBFormatDescriptor(buffer_index=i,data_format=ttnn.bfloat16 if size==2048 else ttnn.float32,page_size=size)
        buffers.append(ttnn.CBDescriptor(core_ranges=cores,total_size=size*pages,format_descriptors=[fmt]))
    ttnn.generic_op([*inputs,out],ttnn.ProgramDescriptor(kernels=kernels,cbs=buffers,semaphores=semaphores))
    return out
