"""Normalize decode block logits over live states and mix their values in one dispatch."""
from pathlib import Path
import ttnn
from .headrows import NUM_CBS, f32_bits
from .rownorm import _vector_unpack_mode


def mix(logits, states, scale, ck):
    _, depth, queries = logits.shape
    width = states.shape[-1]
    if depth > 32 or queries > 16 or width % 32:
        raise ValueError("Expected a single tile of block scores")
    device = states.device()
    outputs = [ttnn.allocate_tensor_on_device(ttnn.Shape((1,1,1,width)),ttnn.float32,ttnn.TILE_LAYOUT,
                                               device,ttnn.DRAM_MEMORY_CONFIG) for _ in range(queries)]
    cols = width//32
    grid = device.compute_with_storage_grid_size()
    n = min(queries*cols,grid.x*grid.y)
    coords = [ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(n)]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c,c) for c in coords])
    jobs = [(c,i*queries*cols//n,(i+1)*queries*cols//n) for i,c in enumerate(coords)]
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity=ck.math_fidelity
    cfg.math_approx_mode=False
    cfg.fp32_dest_acc_en=True
    modes=[ttnn.UnpackToDestMode.Default]*NUM_CBS
    for idx in (0,3,4,7):
        modes[idx]=ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode=_vector_unpack_mode(ttnn)(modes)
    def kernel(file,config,ct,rt):
        return ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix('')/file),core_ranges=cores,
                                     config=config,compile_time_args=ct,runtime_args=rt)
    def args(x):
        return list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    outadd=[x.buffer_address() for x in outputs]
    kernels=[
        kernel('read.cpp',ttnn.ReaderConfigDescriptor(),[depth,queries,cols,*args(logits),*args(states)],
               [(c,[a,b,logits.buffer_address(),states.buffer_address()]) for c,a,b in jobs]),
        kernel('compute.cpp',cfg,[f32_bits(scale)],[(c,[b-a]) for c,a,b in jobs]),
        kernel('write.cpp',ttnn.WriterConfigDescriptor(),[cols,*args(outputs[0])],
               [(c,[a,b,*outadd]) for c,a,b in jobs])]
    buffers=[]
    for i in range(8):
        fmt=ttnn.CBFormatDescriptor(buffer_index=i,data_format=ttnn.float32,page_size=4096)
        buffers.append(ttnn.CBDescriptor(total_size=4096,core_ranges=cores,format_descriptors=[fmt]))
    ttnn.generic_op([logits,states,*outputs],ttnn.ProgramDescriptor(kernels=kernels,cbs=buffers))
    return outputs
