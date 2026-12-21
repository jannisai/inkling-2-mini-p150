"""Change the order of complete encoded block-float tiles without touching their encoded values."""
from pathlib import Path

import ttnn


def permute(weight, *, inverse=False):
    device=weight.device()
    one,experts,k,n=weight.shape
    kt,nt=k//32,n//32
    if (one!=1 or weight.dtype not in (ttnn.bfloat8_b,ttnn.bfloat4_b) or weight.layout!=ttnn.TILE_LAYOUT or
            device.dram_grid_size().x!=8 or k%32 or n%(32*24)):
        raise ValueError("Expected complete eight-bank groups of three block-float tile columns")
    pages=experts*kt*nt
    grid=device.compute_with_storage_grid_size()
    count=min(pages,grid.x*grid.y)
    coords=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(count)]
    cores=ttnn.CoreRangeSet([ttnn.CoreRange(c,c) for c in coords])
    out=ttnn.allocate_tensor_on_device(weight.shape,weight.dtype,weight.layout,device,weight.memory_config())
    read=ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix('')/'copy.cpp'),core_ranges=cores,
                config=ttnn.ReaderConfigDescriptor(),compile_time_args=[kt,nt,int(inverse),*ttnn.TensorAccessorArgs(weight).get_compile_time_args(),
                                                                      *ttnn.TensorAccessorArgs(out).get_compile_time_args()],
                runtime_args=[(c,[weight.buffer_address(),out.buffer_address(),i*pages//count,(i+1)*pages//count])
                              for i,c in enumerate(coords)])
    tile_bytes = 576 if weight.dtype == ttnn.bfloat4_b else 1088
    fmt=ttnn.CBFormatDescriptor(buffer_index=0,data_format=weight.dtype,page_size=tile_bytes)
    buffer=ttnn.CBDescriptor(total_size=16*tile_bytes,core_ranges=cores,format_descriptors=[fmt])
    ttnn.generic_op([weight,out],ttnn.ProgramDescriptor(kernels=[read],cbs=[buffer]))
    return out
