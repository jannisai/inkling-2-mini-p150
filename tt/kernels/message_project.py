"""Project the rank-64 controller to both message gates and apply them in SRAM."""
import ttnn
from .worker_grid import kernel_path, decode_rectangles, row_major_workers
from .headrows import NUM_CBS
from .rownorm import _vector_unpack_mode

def apply(controller, wf, wm, h, m, ck):
    return apply_many([(controller,wf,wm,h,m)],ck)[0]


def apply_many(groups, ck, *, row_io=False, other_requests=()):
    controller,wf,wm,h,m=groups[0]
    rows,width=tuple(h.shape)[-2:]
    assert (rows == 1 or rows % 32 == 0) and width % 32 == 0 and controller.shape[-1] == 64
    device=h.device()
    request_groups=[groups,*other_requests]
    if other_requests and (not row_io or rows!=1 or len(request_groups)>8 or any(len(g)!=len(groups) for g in other_requests)):
        raise ValueError("Multiple request panels need one row per group and matching branches")
    all_outputs=[[ttnn.allocate_tensor_on_device(h.shape,ttnn.float32,ttnn.TILE_LAYOUT,device,ttnn.DRAM_MEMORY_CONFIG) for _ in groups] for _ in request_groups]
    outputs=all_outputs[0]
    if row_io and rows!=1:
        raise ValueError("Short reads need one active row")
    if any(group[1].dtype!=ttnn.float32 or group[2].dtype!=ttnn.float32 for group in groups):
        raise ValueError("Message projection weights must use FP32")
    weight_bytes=4096
    rt,ct=(rows+31)//32,width//32
    grid=device.compute_with_storage_grid_size()
    per_group=min(rt*ct,grid.x*grid.y//len(groups))
    n=per_group*len(groups)
    coords, cores = row_major_workers(grid.x, n, grouped=rows == 1 and decode_rectangles())
    tasks=[(c,i//per_group,(i%per_group)*rt*ct//per_group,((i%per_group)+1)*rt*ct//per_group) for i,c in enumerate(coords)]
    def kernel(file,cfg,params,runtime):
        return ttnn.KernelDescriptor(kernel_source=kernel_path(__file__, file),core_ranges=cores,
                                     config=cfg,compile_time_args=params,runtime_args=runtime,defines=([("SINGLE_ROW_IO","1")] if row_io else [])+
                                     ([("REQUEST_ROWS",str(len(request_groups)))] if other_requests else []))
    args=lambda x:list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    cfg=ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en=True;cfg.math_approx_mode=False;cfg.math_fidelity=ck.math_fidelity
    modes=[ttnn.UnpackToDestMode.Default]*NUM_CBS
    for cb in (3,4):modes[cb]=ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode=_vector_unpack_mode(ttnn)(modes)
    addresses=[[v.buffer_address() for v in group]+[more[index][j].buffer_address() for more in other_requests for j in (0,3,4)]
               for index,group in enumerate(groups)]
    ctargs=[rt,ct,weight_bytes]
    for x in groups[0]:ctargs.extend(args(x))
    programs=[kernel('read.cpp',ttnn.ReaderConfigDescriptor(),ctargs,[(c,[a,b,*addresses[g]]) for c,g,a,b in tasks]),
              kernel('compute.cpp',cfg,[],[(c,[b-a]) for c,g,a,b in tasks]),
              kernel('write.cpp',ttnn.WriterConfigDescriptor(),[rt,ct,*args(outputs[0])],[(c,[a,b,*(o[g].buffer_address() for o in all_outputs)]) for c,g,a,b in tasks])]
    buffers=[]
    for i,pages in ((0,4),(1,4),(2,2),(3,4),(4,2)):
        sz=weight_bytes if i==1 else 4096
        fmt=ttnn.CBFormatDescriptor(buffer_index=i,data_format=wf.dtype if i==1 else ttnn.float32,page_size=sz)
        buffers.append(ttnn.CBDescriptor(core_ranges=cores,total_size=pages*sz,format_descriptors=[fmt]))
    ttnn.generic_op([*(t for r in request_groups for g in r for t in g),*(t for output in all_outputs for t in output)],ttnn.ProgramDescriptor(kernels=programs,cbs=buffers))
    return all_outputs if other_requests else outputs
