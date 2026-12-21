# SPDX-License-Identifier: MIT
"""Consume packed gate/up columns of one draft block in a single program."""
from pathlib import Path
import ttnn
from .worker_grid import row_major_workers


def swiglu(x, mode):
    device = x.device()
    shape = tuple(x.shape)
    if (len(shape)!=4 or shape[:2]!=(1,1) or shape[-1]!=18432 or not 1<=shape[-2]<=128
            or x.layout != ttnn.TILE_LAYOUT or x.dtype != ttnn.bfloat16
            or x.memory_config() != ttnn.DRAM_MEMORY_CONFIG or mode not in ("bf","fp","round")):
        raise ValueError("Expected a tiled BF16 DSpark gate/up matrix in DRAM")
    out = ttnn.allocate_tensor_on_device(ttnn.Shape((1,1,shape[-2],9216)),ttnn.bfloat16,ttnn.TILE_LAYOUT,
                                          device, ttnn.DRAM_MEMORY_CONFIG)
    grid = device.compute_with_storage_grid_size()
    n = min(96,grid.x*grid.y)
    coords, cores = row_major_workers(grid.x,n,grouped=True)
    pages = (shape[-2]+31)//32 * 288
    args = [(c, [x.buffer_address(),out.buffer_address(),i*pages//n,(i+1)*pages//n])
            for i,c in enumerate(coords)]
    access = [v for t in (x,out) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    here = Path(__file__).with_suffix("")
    def kernel(file,cfg,extra=()):
        return ttnn.KernelDescriptor(kernel_source=str(here/file),core_ranges=cores,config=cfg,compile_time_args=access,
                                     runtime_args=args,defines=list(extra))
    compute = ttnn.ComputeConfigDescriptor()
    compute.math_fidelity = ttnn.MathFidelity.HiFi4
    compute.fp32_dest_acc_en = mode != "bf"
    compute.math_approx_mode = False
    kernels = [kernel("read.cpp",ttnn.ReaderConfigDescriptor()),
               kernel("math.cpp",compute,[("ROUND_BF16","1")] if mode=="round" else []),
               kernel("write.cpp",ttnn.WriterConfigDescriptor())]
    cbs = []
    for i,count in ((0,2*((pages+n-1)//n)),(1,2),(2,(pages+n-1)//n)):
        fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16,page_size=2048)
        cbs.append(ttnn.CBDescriptor(total_size=count*2048,core_ranges=cores,format_descriptors=[fmt]))
    ttnn.generic_op([x,out],ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[]))
    return out
