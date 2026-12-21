"""Compute all three rank-64 message controllers using the serial kernels' 36 partial sums."""
from pathlib import Path

import ttnn
from .worker_grid import decode_workers

from .rowproj import RowProj, slot_sum


def project(rows, weights, *, other_requests=()):
    device = rows[0][0].device()
    grid = device.compute_with_storage_grid_size()
    requests = [rows,*other_requests]
    branches = len(rows)
    workers = 36*branches
    if (branches not in ((1,3) if other_requests else (3,)) or len(weights) != branches
            or not 1 <= len(requests) <= 8 or any(len(r)!=branches for r in requests) or grid.x*grid.y < workers or
            any(tuple(w.shape) != (1,1,4608,64) for w in weights)):
        raise ValueError("Expected three 4608 by 64 controllers and 108 workers")
    dtype = weights[0].dtype
    if dtype not in (ttnn.bfloat16, ttnn.float32) or any(w.dtype != dtype for w in weights):
        raise ValueError("All three weight tensors must use the same floating-point format")
    coords, cores = decode_workers(grid.x, workers)
    request_outputs = [[ttnn.allocate_tensor_on_device(ttnn.Shape((1,1,1,64)),ttnn.float32,ttnn.TILE_LAYOUT,
                                               device,ttnn.DRAM_MEMORY_CONFIG) for _ in rows] for _ in requests]
    outputs = request_outputs[0]
    destinations = [device.worker_core_from_logical_core(coords[j]) for j in range(0,workers,18)]
    def accessor(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    # INKLING_ROWPROJ_SLOT_SUM=1: the leaders add their partial rows from blocks of three receive tiles (math.cpp).
    defines = ([("REQUEST_ROWS",str(len(requests)))] if other_requests else
               [("SLOT_SUM","1")] if slot_sum() else [])
    def kernel(name, config, constants, runtime):
        return ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix('')/name),
                   core_ranges=cores,config=config,compile_time_args=constants,runtime_args=runtime,
                   defines=defines)
    read,write,math = [],[],[]
    for i,c in enumerate(coords):
        column,stripe = divmod(i,18)
        branch,half = divmod(column,2)
        x,m = rows[branch]
        leader = destinations[column]
        read.append((c,[x.buffer_address(),m.buffer_address(),weights[branch].buffer_address(),half,stripe,
                         *(v.buffer_address() for req in other_requests for v in req[branch])]))
        write.append((c,[outputs[branch].buffer_address(),half,stripe,leader.x,leader.y,
                          *(o[branch].buffer_address() for o in request_outputs[1:])]))
        math.append((c,[stripe]))
    ck = RowProj(device,4608,64,fp32_inputs=True).compute_cfg
    weight_bytes = 2048 if dtype == ttnn.bfloat16 else 4096
    programs = [kernel('read.cpp',ttnn.ReaderConfigDescriptor(),[weight_bytes,*accessor(rows[0][0]),*accessor(weights[0])],read),
                kernel('math.cpp',ck,[],math),
                kernel('write.cpp',ttnn.WriterConfigDescriptor(),accessor(outputs[0]),write)]
    buffers = []
    for index,pages,fmt,size in [(0,8,ttnn.float32,4096),(1,8,dtype,weight_bytes),
                                 (2,2,ttnn.float32,4096),(3,36,ttnn.float32,4096)]:
        f = ttnn.CBFormatDescriptor(buffer_index=index,data_format=fmt,page_size=size)
        buffers.append(ttnn.CBDescriptor(total_size=pages*size,core_ranges=cores,format_descriptors=[f]))
    sem = ttnn.SemaphoreDescriptor(0,ttnn.CoreType.WORKER,cores,0)
    operands = [v for request in requests for pair in request for v in pair]
    ttnn.generic_op([*operands,*weights,*(v for request in request_outputs for v in request)],ttnn.ProgramDescriptor(kernels=programs,cbs=buffers,semaphores=[sem]))
    return request_outputs if other_requests else outputs
