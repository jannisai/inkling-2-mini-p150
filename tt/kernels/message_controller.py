"""Normalize both message inputs and project their concatenation to rank 64."""
from pathlib import Path
import ttnn
from .worker_grid import row_major_workers
from .headrows import NUM_CBS,f32_bits
from .rownorm import _vector_unpack_mode

def controller(hidden,message,weight,eps,ck):
    rows,width=tuple(hidden.shape)[-2:]
    assert tuple(hidden.shape)==tuple(message.shape) and width==2304 and rows%32==0
    assert tuple(weight.shape)==(1,1,2*width,64)
    device=hidden.device()
    out=ttnn.allocate_tensor_on_device(ttnn.Shape((1,1,rows,64)),ttnn.float32,ttnn.TILE_LAYOUT,device,ttnn.DRAM_MEMORY_CONFIG)
    rt,cols=rows//32,width//32
    grid=device.compute_with_storage_grid_size()
    count=min(rt*2,grid.x*grid.y)
    coords, cores = row_major_workers(grid.x, count)
    runs=[(c,i*rt*2//count,(i+1)*rt*2//count) for i,c in enumerate(coords)]
    def kernel(f,cfg,ct,ra):
        return ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix('')/f),core_ranges=cores,config=cfg,
                                     compile_time_args=ct,runtime_args=ra)
    arg=lambda t:list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    cfg=ttnn.ComputeConfigDescriptor();cfg.math_fidelity=ck.math_fidelity;cfg.math_approx_mode=False;cfg.fp32_dest_acc_en=True
    modes=[ttnn.UnpackToDestMode.Default]*NUM_CBS
    for i in (0,3):modes[i]=ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode=_vector_unpack_mode(ttnn)(modes)
    inputs=[hidden,message,weight]
    params=[cols]
    for x in inputs:params.extend(arg(x))
    addrs=[x.buffer_address() for x in inputs]
    kernels=[kernel('read.cpp',ttnn.ReaderConfigDescriptor(),params,[(c,[a,b,*addrs]) for c,a,b in runs]),
             kernel('compute.cpp',cfg,[cols,f32_bits(1/width),f32_bits(eps)],[(c,[b-a]) for c,a,b in runs]),
             kernel('write.cpp',ttnn.WriterConfigDescriptor(),arg(out),[(c,[a,b,out.buffer_address()]) for c,a,b in runs])]
    buffers=[]
    for i,pages in ((0,cols),(1,16),(2,2),(3,1),(4,2*cols)):
        fmt=ttnn.CBFormatDescriptor(buffer_index=i,data_format=ttnn.float32,page_size=4096)
        buffers.append(ttnn.CBDescriptor(core_ranges=cores,total_size=4096*pages,format_descriptors=[fmt]))
    ttnn.generic_op([*inputs,out],ttnn.ProgramDescriptor(kernels=kernels,cbs=buffers))
    return out
