"""Gather BF16 rows into expert tiles, filling every unassigned row locally."""
from pathlib import Path

import ttnn
from .worker_grid import row_major_workers


def pack(x, dest, tokens, output_rows, out=None):
    width = x.shape[-1]
    assert x.dtype==ttnn.bfloat16 and tokens%32==output_rows%32==width%32==0
    device = x.device()
    rows = ttnn.reshape(ttnn.to_layout(x,ttnn.ROW_MAJOR_LAYOUT),(tokens,width))
    if out is None:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape((output_rows,width)),x.dtype,ttnn.TILE_LAYOUT,
                                         device,ttnn.DRAM_MEMORY_CONFIG)
    grid = device.compute_with_storage_grid_size()
    groups = output_rows//32
    count = min(groups,grid.x*grid.y)
    coords, cores = row_major_workers(grid.x, count)
    chunks = [(c,i*groups//count,(i+1)*groups//count) for i,c in enumerate(coords)]
    columns = width//32
    def kernel(name,cfg,ct,rt):
        return ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix('')/name),core_ranges=cores,
                config=cfg,compile_time_args=ct,runtime_args=rt)
    def accessor(x):return list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    kernels = [
        kernel("read.cpp",ttnn.ReaderConfigDescriptor(),[tokens,width,*accessor(rows),*accessor(dest)],
               [(c,[rows.buffer_address(),dest.buffer_address(),a,b]) for c,a,b in chunks]),
        kernel("tilize.cpp",ttnn.ComputeConfigDescriptor(),[columns],[(c,[b-a]) for c,a,b in chunks]),
        kernel("write.cpp",ttnn.WriterConfigDescriptor(),[columns,*accessor(out)],
               [(c,[out.buffer_address(),a,b]) for c,a,b in chunks])]
    buffers = []
    max_groups = (groups+count-1)//count
    for i,dt,size,pages in ((0,x.dtype,2048,2*columns),(2,x.dtype,2048,2*columns),
                            (3,ttnn.uint32,256,tokens//8),(4,ttnn.uint32,128,max_groups),
                            (5,x.dtype,width*2,1)):
        fmt=ttnn.CBFormatDescriptor(buffer_index=i,data_format=dt,page_size=size)
        buffers.append(ttnn.CBDescriptor(total_size=size*pages,core_ranges=cores,format_descriptors=[fmt]))
    ttnn.generic_op([rows,dest,out],ttnn.ProgramDescriptor(kernels=kernels,cbs=buffers))
    return out
