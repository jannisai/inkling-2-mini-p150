"""Normalize tiled FP32 activation rows using one SFPU program and one DRAM read."""
import math
import os
import ttnn
from .worker_grid import prompt_kernels, kernel_path, row_major_workers, row_worker_count
from models.demos.inkling.tt.kernels.headrows import f32_bits, NUM_CBS
from models.demos.inkling.tt.kernels.rownorm import _vector_unpack_mode

def fold_scales(weight):
    """Pack one 2,304-element weight into twelve tiles, six groups of 32 channels per tile.

    SFPU vectors select four rows and eight columns. Replicate the six rows
    four times on the host so the inner loop needs only a register load.
    """
    import torch
    panel = torch.zeros((12, 8, 32), dtype=torch.float32)
    panel[:, :6] = weight.reshape(12, 6, 32)
    return panel.repeat_interleave(4, dim=1).permute(1, 0, 2).reshape(1, 1, 32, 12*32).contiguous()


def normalize(x,eps,dtype=None,weight=None):
    width=x.shape[-1]
    rows=math.prod(tuple(x.shape)[:-1])
    assert x.shape[-2]%32==0 and width%32==0 and x.dtype==ttnn.float32
    dtype=x.dtype if dtype is None else dtype
    device=x.device()
    target=ttnn.allocate_tensor_on_device(x.shape,dtype,ttnn.TILE_LAYOUT,device,ttnn.DRAM_MEMORY_CONFIG)
    cols=width//32
    grid=device.compute_with_storage_grid_size()
    jobs=rows//32
    count=row_worker_count(jobs,grid.x*grid.y)
    coords, cores = row_major_workers(grid.x, count)
    runs=[(c,i*jobs//count,(i+1)*jobs//count) for i,c in enumerate(coords)]
    group = 3 if os.getenv("INKLING_GROUP_RMS") == "1" and cols % 3 == 0 else 1
    common = os.getenv("INKLING_COMMON_ARGS") == "1"
    compact = weight is not None and tuple(weight.shape) == (1,1,1,width)
    # Publish a row in stripes so the first squares can issue before
    # the last DRAM response. Keep every tile until the normalized write.
    io = os.getenv("INKLING_RMS_IO", "0")
    eligible = cols == 72
    stripe = 12 if eligible and io in ("read", "pipe") else cols
    panel = weight is not None and tuple(weight.shape)==(1,1,32,width//6)
    six = panel and os.getenv("INKLING_RMS_SIX") == "1" and group == 3
    written = 12 if eligible and io in ("write", "pipe") else (6 if six else group)
    copies = 2 if eligible and jobs > count and io in ("double", "pipe") else 1
    flags = [("RMS_STRIPE", str(stripe)), ("RMS_WRITE", str(written)), ("INK_COMMON",str(int(common))), ("OUTPUT_GROUP", str(group))]
    triples = os.getenv("INKLING_RMS_TRIPLES", "0")
    if eligible and (triples == "1" or (triples == "auto" and (rows <= 4224 or (panel and six)))):
        flags.append(("RMS_TRIPLES", "1"))
    if six:
        flags.append(("INK_RMS_SIX", "1"))
    if panel:
        assert eligible and group==3
        flags.append(("RMS_SCALE_PANEL","1"))
    if weight is not None:
        flags.append(("WIDE_WEIGHT", "1"))
    if compact:
        flags.append(("WIDE_BCAST_WEIGHT", "1"))
    if os.getenv("INKLING_RMS_BCAST") in ("col", "both") and not six:
        flags.append(("WIDE_BCAST_GAIN", "1"))

    link = "norm" if dtype == ttnn.float32 and not common else None
    def kernel(name,cfg,ct,rt):
        tensor_args = {"read.cpp": [x] + ([] if weight is None else [weight]),
                       "write.cpp": [target], "compute.cpp": []}[name]
        shared = [jobs, count, grid.x] + [t.buffer_address() for t in tensor_args] if common else []
        return prompt_kernels(rows, link, kernel_source=kernel_path(__file__, name),core_ranges=cores,config=cfg,
                                     compile_time_args=ct,runtime_args=[] if common else rt,common_runtime_args=shared,defines=flags)
    cfg=ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en=True
    if six:
        cfg.dst_full_sync_en = True
    cfg.math_approx_mode=False
    cfg.math_fidelity=ttnn.MathFidelity.HiFi4
    modes=[ttnn.UnpackToDestMode.Default]*NUM_CBS
    modes[:2]=[ttnn.UnpackToDestMode.UnpackToDestFp32]*2
    cfg.unpack_to_dest_mode=_vector_unpack_mode(ttnn)(modes)
    if weight is not None:
        assert (compact or panel or tuple(weight.shape)==(1,1,32,width)) and weight.dtype==ttnn.float32
        modes[3]=ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode=_vector_unpack_mode(ttnn)(modes)
    size=4096 if dtype==ttnn.float32 else 2048
    program=[*kernel('read.cpp',ttnn.ReaderConfigDescriptor(),[cols,*ttnn.TensorAccessorArgs(x).get_compile_time_args()]+([] if weight is None else list(ttnn.TensorAccessorArgs(weight).get_compile_time_args())),
                    [(c,[x.buffer_address(),a,b]+([] if weight is None else [weight.buffer_address()])) for c,a,b in runs]),
             *kernel('compute.cpp',cfg,[cols,f32_bits(1/width),f32_bits(eps)],[(c,[b-a]) for c,a,b in runs]),
             *kernel('write.cpp',ttnn.WriterConfigDescriptor(),[cols,size,*ttnn.TensorAccessorArgs(target).get_compile_time_args()],
                    [(c,[target.buffer_address(),a,b]) for c,a,b in runs])]
    cbs=[]
    for idx,pages,dt,sz in [(0,cols*copies,ttnn.float32,4096),(1,1,ttnn.float32,4096),(2,2*max(2,written),dtype,size)]+([] if weight is None else [(3,cols//6 if panel else cols,ttnn.float32,4096)]):
        fmt=ttnn.CBFormatDescriptor(buffer_index=idx,data_format=dt,page_size=sz)
        cbs.append(ttnn.CBDescriptor(total_size=pages*sz,core_ranges=cores,format_descriptors=[fmt]))
    ttnn.generic_op([x,target]+([] if weight is None else [weight]),ttnn.ProgramDescriptor(kernels=program,cbs=cbs))
    return target
