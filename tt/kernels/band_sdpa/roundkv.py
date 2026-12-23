# SPDX-License-Identifier: MIT
"""Convert a full FP32 head tile to native BFP4_B in one transfer program."""
from pathlib import Path
import math
import ttnn
from models.demos.inkling.tt.kernels.worker_grid import row_major_workers

def supported(x):
    return (len(x.shape)==4 and x.dtype==ttnn.float32 and x.layout==ttnn.TILE_LAYOUT and
        x.shape[-2]%32==0 and x.shape[-1]%32==0 and
        x.memory_config().memory_layout==ttnn.TensorMemoryLayout.INTERLEAVED)

def pack_global(x, mode='best', batch=2, dual=True):
    if mode not in ('best','peak') or batch not in (1,2,4):raise ValueError("Invalid cache rounding setting")
    if not supported(x):raise ValueError("Expected complete, interleaved, tiled FP32 head rows")
    dev=x.device()
    tiles=math.prod(x.shape)//1024
    if tiles<1:raise ValueError("Empty cache block")
    y=ttnn.allocate_tensor_on_device(ttnn.Shape(tuple(x.shape)),ttnn.bfloat4_b,
                                    ttnn.TILE_LAYOUT,dev,ttnn.DRAM_MEMORY_CONFIG)
    grid=dev.compute_with_storage_grid_size()
    sides=2 if dual and tiles>=2 else 1
    count=min(tiles//sides,grid.x*grid.y)
    coords,cores=row_major_workers(grid.x,count)
    def cb(idx,page):
        d=ttnn.CBFormatDescriptor(buffer_index=idx,data_format=ttnn.uint32,page_size=page)
        return ttnn.CBDescriptor(core_ranges=cores, total_size=page*batch,format_descriptors=[d])
    args=lambda t:list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    buffers=[]
    kernels=[]
    for side in range(sides):
        cfg=ttnn.ReaderConfigDescriptor() if side==0 else ttnn.WriterConfigDescriptor()
        buffers.extend([cb(2*side,4096),cb(2*side+1,576)])
        runtime=[(coord,[x.buffer_address(),y.buffer_address(),sides*i+side,tiles,count*sides])
                 for i,coord in enumerate(coords)]
        source=Path(__file__).with_name('round_transfer.cpp')
        kernels.append(ttnn.KernelDescriptor(kernel_source=str(source),core_ranges=cores,config=cfg,
                       compile_time_args=[side,2 if mode=='best'else 1,batch,*args(x),*args(y)],runtime_args=runtime))
    ttnn.generic_op([x,y],ttnn.ProgramDescriptor(kernels=kernels,cbs=buffers))
    return y
