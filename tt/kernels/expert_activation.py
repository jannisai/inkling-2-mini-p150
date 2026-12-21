"""Compute a single-pass softcapped SwiGLU over a fused gate/up projection."""
from pathlib import Path
import os
import ttnn
from .worker_grid import decode_rectangles, row_major_workers
from models.demos.inkling.tt.kernels import expert_combine

def activate(gu, approx=False, *, decode_slots=None, pack_slots=None):
    rows,ff=gu.shape[-2],gu.shape[-1]//2
    if decode_slots is None:
        tile_rows = rows // 32
        shape = (rows, ff)
    else:
        if not 1 <= rows <= 32 or gu.shape[-3] != decode_slots or ff % 32:
            raise ValueError("Expected one gate/up tile per expert and feature tile")
        tile_rows = decode_slots
        shape = (1, decode_slots, rows, ff)
    if pack_slots is None:
        pack_slots = int(os.getenv("INKLING_DECODE_ACTIVATION_PACK", "1")) if decode_slots == 8 and rows == 1 else 1
    if pack_slots not in (1, 2, 4, 8) or (pack_slots != 1 and (decode_slots != 8 or rows != 1)):
        raise ValueError("Expert row packing supports groups of two, four or eight decode slots")
    tile_rows //= pack_slots
    ft,tiles=ff//32,tile_rows*(ff//32)
    device=gu.device()
    out=ttnn.allocate_tensor_on_device(ttnn.Shape(shape),ttnn.bfloat16,ttnn.TILE_LAYOUT,device,ttnn.DRAM_MEMORY_CONFIG)
    grid=device.compute_with_storage_grid_size()
    count=min(tiles,grid.x*grid.y)
    coords, cores = row_major_workers(grid.x, count, grouped=decode_slots is not None and rows == 1 and decode_rectangles())
    r,c,w=[],[],[]
    for i,coord in enumerate(coords):
        begin,end=i*tiles//count,(i+1)*tiles//count
        r.append((coord,[gu.buffer_address(),begin,end]))
        w.append((coord,[out.buffer_address(),begin,end]))
        c.append((coord,[end-begin]))
    def args(t):return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    def kernel(path,cfg,ct,rt):
        return ttnn.KernelDescriptor(kernel_source=str(path),core_ranges=cores,config=cfg,compile_time_args=ct,runtime_args=rt)
    base=Path(__file__).parent
    cfg=ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en=True
    cfg.math_approx_mode=approx
    cfg.math_fidelity=ttnn.MathFidelity.HiFi4
    reader = base/'expert_activation'/('reader.cpp' if pack_slots == 1 else 'compact_read.cpp')
    # INKLING_ACTIVATION_STAGE=1 (read per call): packed slots' output tiles staged side by side and written with one
    # wait per job (staged_write.cpp) instead of one per tile; the same bytes.
    staged = pack_slots != 1 and os.getenv("INKLING_ACTIVATION_STAGE") == "1"
    writer = (Path(expert_combine.__file__).with_suffix('')/'writer.cpp' if pack_slots == 1
              else base/'expert_activation'/('staged_write.cpp' if staged else 'compact_write.cpp'))
    reader_ct = [ft] if pack_slots == 1 else [ft, pack_slots]
    writer_ct = [1] if pack_slots == 1 else [ft, pack_slots]
    kernels=[kernel(reader,ttnn.ReaderConfigDescriptor(),reader_ct+args(gu),r),
             kernel(base/'expert_activation/compute.cpp',cfg,[],c),
             kernel(writer,ttnn.WriterConfigDescriptor(),writer_ct+args(out),w)]
    cbs=[]
    for idx,pages in [(0,4),(2,2)] + ([(3,pack_slots if staged else 1)] if pack_slots != 1 else []):
        fmt=ttnn.CBFormatDescriptor(buffer_index=idx,data_format=ttnn.bfloat16,page_size=2048)
        cbs.append(ttnn.CBDescriptor(total_size=pages*2048,core_ranges=cores,format_descriptors=[fmt]))
    ttnn.generic_op([gu,out],ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs))
    return out
