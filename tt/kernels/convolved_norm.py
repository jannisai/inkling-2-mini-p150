"""Normalize the exact FP32 convolution output on a spare Tensix core in the same program."""
from pathlib import Path
import ttnn
from .headrows import NUM_CBS
from .rownorm import _vector_unpack_mode, f32_bits, output_memory
from .worker_grid import row_major_workers


def extend(device, result, kernels, buffers, workers):
    grid=device.compute_with_storage_grid_size()
    if workers>=grid.x*grid.y:
        raise ValueError("Fused convolution RMS needs a free worker")
    count=workers+1
    coords,all_cores=row_major_workers(grid.x,count,grouped=True)
    leader=coords[-1]
    core=ttnn.CoreRangeSet([ttnn.CoreRange(leader,leader)])
    # Register 16 is deliberately at one L1 address across sender cores and the receiver.
    # The different accumulation and output CBs belong only to the receiver.
    for i,tiles,scope in ((16,3,all_cores),(18,1,core),(19,3,core)):
        fmt=ttnn.CBFormatDescriptor(buffer_index=i,data_format=ttnn.float32,page_size=4096)
        buffers.append(ttnn.CBDescriptor(total_size=tiles*4096,core_ranges=scope,format_descriptors=[fmt]))
    norm=ttnn.allocate_tensor_on_device(result.shape,ttnn.float32,ttnn.TILE_LAYOUT,device,
                                         output_memory(result,ttnn.float32,weighted=False))
    sem=ttnn.SemaphoreDescriptor(0,ttnn.CoreType.WORKER,all_cores,0)
    cfg=ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity=ttnn.MathFidelity.HiFi4
    cfg.math_approx_mode=False
    cfg.fp32_dest_acc_en=True
    modes=[ttnn.UnpackToDestMode.Default]*NUM_CBS
    modes[16]=ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode=_vector_unpack_mode(ttnn)(modes)
    path=Path(__file__).parent
    def stage(file,config,const,rt):
        return ttnn.KernelDescriptor(kernel_source=str(file),core_ranges=core,config=config,compile_time_args=const,
                                     runtime_args=[(leader,rt)])
    kernels.extend([stage(path/"convolved_norm"/"receive.cpp",ttnn.ReaderConfigDescriptor(),[workers],[]),
                    stage(path/"rownorm"/"compute.cpp",cfg,[16,17,18,19,3,f32_bits(1/2304),f32_bits(1e-6)],[]),
                    stage(path/"rownorm"/"writer.cpp",ttnn.WriterConfigDescriptor(),
                          [19,2304,*ttnn.TensorAccessorArgs(norm).get_compile_time_args()],[norm.buffer_address()])])
    return norm,sem


def normalize(x,history,current_weight,past_weights,residual):
    from .decode_conv import _run
    if tuple(x.shape)!=(1,1,1,2304) or tuple(residual.shape)!=(1,1,1,2304):
        raise ValueError("Expected one 2304-wide request and residual")
    if x.dtype!=ttnn.float32:
        x=ttnn.typecast(x,ttnn.float32)
    return _run(x,history,current_weight,past_weights,None,tokens=1,residual=residual,norm=True)
