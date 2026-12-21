"""Apply softcapped SwiGLU to two or four requests per SFPU tile."""
from pathlib import Path
import ttnn
from .worker_grid import row_major_workers


def activate(gates, *, packed, pair_count=0, quads=False):
    from .request_expert_down import panel_memory
    count = pair_count or len(gates)
    source = panel_memory("gate", count) if pair_count else ttnn.DRAM_MEMORY_CONFIG
    destination = panel_memory("hidden", count) if packed else ttnn.DRAM_MEMORY_CONFIG
    if quads and not (packed and pair_count):
        raise ValueError("A quad requires both projections in the packed layout")
    packs = (count + 3) // 4 if quads else (count + 1) // 2
    if pair_count:
        gates = [gates]
    shape = (1,packs,32,2304) if pair_count else (1,8,1,2304)
    if not 2 <= count <= 32:
        raise ValueError("Grouped expert activation takes two to thirty-two requests")
    device = gates[0].device()
    for gate in gates:
        if (tuple(gate.shape) != shape or gate.dtype != ttnn.bfloat16 or gate.layout != ttnn.TILE_LAYOUT
                or gate.device() != device or gate.memory_config() != source):
            raise ValueError("Expected a private compact BF16 gate/up output on the shared P150")
    shape = (1,packs,32,1152) if packed else (1,8,1,1152)
    outputs = [ttnn.allocate_tensor_on_device(ttnn.Shape(shape),ttnn.bfloat16,ttnn.TILE_LAYOUT,
                 device,destination) for _ in range(1 if packed else count)]
    tiles = packs * 36
    grid = device.compute_with_storage_grid_size()
    workers = min(tiles, grid.x*grid.y)
    from .qkv_stage import append_reads
    staged = append_reads("activation", workers)
    if staged:
        workers = len(staged.coords)
    coords, cores = (staged.coords, staged.cores) if staged else row_major_workers(grid.x, workers, grouped=True)
    read,compute,write = [],[],[]
    for i,c in enumerate(coords):
        first,stop = i*tiles//workers,(i+1)*tiles//workers
        read.append((c,[*[t.buffer_address() for t in gates],first,stop]))
        compute.append((c,[stop-first]))
        write.append((c,[*[t.buffer_address() for t in outputs],first,stop]))
    ck=ttnn.ComputeConfigDescriptor()
    ck.fp32_dest_acc_en=True
    ck.math_approx_mode=False
    ck.math_fidelity=ttnn.MathFidelity.HiFi4
    here=Path(__file__).with_suffix("")
    def kernel(path,config,ct,args):
        return ttnn.KernelDescriptor(kernel_source=str(path),core_ranges=cores,config=config,compile_time_args=ct,runtime_args=args)
    def accessor(t):return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    kernels=[
        kernel(here/('pairs.cpp' if pair_count else 'read.cpp'),ttnn.ReaderConfigDescriptor(),[count,*accessor(gates[0])],read),
        kernel(here.parent/'expert_activation/compute.cpp',ck,[],compute),
        kernel(here/'write.cpp',ttnn.WriterConfigDescriptor(),[count,int(packed),*accessor(outputs[0])],write)]
    buffers=[]
    for idx,pages in [(0,4),(2,2)]+([] if packed else [(3,8)]):
        spec=ttnn.CBFormatDescriptor(buffer_index=idx,data_format=ttnn.bfloat16,page_size=2048)
        buffers.append(ttnn.CBDescriptor(total_size=pages*2048,core_ranges=cores,format_descriptors=[spec]))
    more = []
    if staged:
        more = staged.tensors
        kernels.append(staged.kernel)
    ttnn.generic_op([*gates,*more,*outputs],ttnn.ProgramDescriptor(kernels=kernels,cbs=buffers))
    return outputs[0] if packed else outputs
