"""A stable single-program FP32 softmax including the causal, relative and sink terms."""
from pathlib import Path
import ttnn
from .worker_grid import row_major_workers
from models.demos.inkling.tt.kernels.headrows import NUM_CBS
from models.demos.inkling.tt.kernels.rownorm import _vector_unpack_mode


def fused(scores, relative, sink, position, window):
    heads, queries, keys = scores.shape
    extent = relative.shape[-1]
    assert 0 <= position <= keys-queries and (queries % 32 == keys % 32 == extent % 32 == 0)
    assert heads % 8 == 0 and tuple(sink.shape) == (queries, heads)
    assert tuple(relative.shape) == (queries, heads, extent) and keys <= 2048
    inp = [ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT) for x in (scores, relative, sink)]
    device = scores.device()
    out = ttnn.allocate_tensor_on_device(scores.shape, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT,
                                          device, ttnn.DRAM_MEMORY_CONFIG)
    tiles = (keys+1024)//1024
    grid = device.compute_with_storage_grid_size()
    jobs = heads*queries
    count = min(jobs,grid.x*grid.y)
    coords, cores = row_major_workers(grid.x, count)
    intervals = [(c,i*jobs//count,(i+1)*jobs//count) for i,c in enumerate(coords)]
    directory = Path(__file__).with_suffix('')
    def kernel(name,config,ct,rt):
        return ttnn.KernelDescriptor(kernel_source=str(directory/name),config=config,core_ranges=cores,
                                     compile_time_args=ct,runtime_args=rt)
    ct = [heads,queries,keys,extent,window]
    for x in inp:
        ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en=True
    cfg.math_approx_mode=False
    cfg.math_fidelity=ttnn.MathFidelity.HiFi4
    modes=[ttnn.UnpackToDestMode.Default]*NUM_CBS
    for i in (0,1,2,4):
        modes[i]=ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode=_vector_unpack_mode(ttnn)(modes)
    addr=[x.buffer_address() for x in inp]
    programs=[kernel('read.cpp',ttnn.ReaderConfigDescriptor(),ct,[(c,addr+[a,b,position]) for c,a,b in intervals]),
              kernel('compute.cpp',cfg,[tiles],[(c,[b-a]) for c,a,b in intervals]),
              kernel('write.cpp',ttnn.WriterConfigDescriptor(),[keys,*ttnn.TensorAccessorArgs(out).get_compile_time_args()],
                     [(c,[out.buffer_address(),a,b]) for c,a,b in intervals])]
    buffers=[]
    for i,count,page in ((0,2*tiles,4096),(1,2*tiles,4096),(2,tiles,4096),(3,1,4096),(4,tiles,4096),
                         (5,2*tiles,4096),(6,1,extent*4),(7,1,((heads*4+63)//64)*64)):
        fmt=ttnn.CBFormatDescriptor(buffer_index=i,data_format=ttnn.float32,page_size=page)
        buffers.append(ttnn.CBDescriptor(total_size=count*page,core_ranges=cores,format_descriptors=[fmt]))
    ttnn.generic_op([*inp,out],ttnn.ProgramDescriptor(kernels=programs,cbs=buffers))
    return ttnn.to_layout(out,ttnn.TILE_LAYOUT)
