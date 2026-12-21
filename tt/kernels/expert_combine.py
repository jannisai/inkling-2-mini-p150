"""Single-dispatch eight-expert weighted sum using diagonal FP32 gain tiles."""
from pathlib import Path
import ttnn
from .worker_grid import row_major_workers
from models.demos.inkling.tt.kernels import routed_projection

def combine(rows, gains, tokens, width, strip=4):
    device=rows.device()
    nt=width//32
    out=ttnn.allocate_tensor_on_device(ttnn.Shape((1,1,tokens,width)),ttnn.bfloat16,
                                      ttnn.TILE_LAYOUT,device,ttnn.DRAM_MEMORY_CONFIG)
    grid=device.compute_with_storage_grid_size()
    jobs=tokens//32*(nt//strip)
    count=min(jobs,grid.x*grid.y)
    coords, cores = row_major_workers(grid.x, count)
    r,c,w=[],[],[]
    for i,coord in enumerate(coords):
        first,end=i*jobs//count,(i+1)*jobs//count
        r.append((coord,[rows.buffer_address(),gains.buffer_address(),first,end]))
        c.append((coord,[end-first]))
        w.append((coord,[out.buffer_address(),first,end]))
    def args(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    def kernel(path,cfg,ct,rt):
        return ttnn.KernelDescriptor(kernel_source=str(path),core_ranges=cores,config=cfg,
                                     compile_time_args=ct,runtime_args=rt)
    root=Path(__file__).with_suffix("")
    cfg=ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity=ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en=True
    cfg.dst_full_sync_en=strip>4
    cfg.math_approx_mode=False
    programs=[kernel(root/'reader.cpp',ttnn.ReaderConfigDescriptor(),[tokens,nt,strip]+args(rows)+args(gains),r),
              kernel(Path(routed_projection.__file__).with_suffix('')/'matmul.cpp',cfg,[8,strip],c),
              kernel(root/'writer.cpp',ttnn.WriterConfigDescriptor(),[strip]+args(out),w)]
    cbs=[]
    for idx,pages,dt,sz in [(0,8,ttnn.float32,4096),(1,16*strip,ttnn.bfloat16,2048),
                             (2,2*strip,ttnn.bfloat16,2048),(3,1,ttnn.uint32,1024)]:
        fmt=ttnn.CBFormatDescriptor(buffer_index=idx,data_format=dt,page_size=sz)
        cbs.append(ttnn.CBDescriptor(total_size=pages*sz,core_ranges=cores,format_descriptors=[fmt]))
    ttnn.generic_op([rows,gains,out],ttnn.ProgramDescriptor(kernels=programs,cbs=cbs))
    return out
