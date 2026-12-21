"""Calculate independent compact sliding masks in disjoint worker ranges using the existing RelBias arithmetic."""
import ttnn
from .relbias import SLIDING
from .worker_grid import row_major_workers


def grouped_masks(items,workers_per_request=None):
    """Return one mask per request, or None when its ordinary descriptor must be used."""
    count=len(items)
    if not 2<=count<=8:
        return None
    first,*sources=items[0]
    if first is None:
        return None
    signature=(first.scale_bits,first.mask_bits,first.f32,first.compute_defines)
    for op,r,pos,table in items:
        if (op is None or op.device!=first.device or op.mode!=SLIDING or op.relative_window or op.window is not None
                or (op.H,op.E,op.s)!=(24,1024,1088) or not op.fits(r,pos,table) or pos.is_sharded()
                or signature!=(op.scale_bits,op.mask_bits,op.f32,op.compute_defines)):
            return None
        if any(x.memory_config()!=y.memory_config() or tuple(x.padded_shape)!=tuple(y.padded_shape)
               for x,y in zip((r,pos,table),sources,strict=True)):
            return None
    grid=first.device.compute_with_storage_grid_size()
    per=min(first.n_tiles,grid.x*grid.y//count)
    if workers_per_request is not None:
        if not 1<=workers_per_request<=per:
            raise ValueError(f"{count} requests allow at most {per} workers each")
        per=workers_per_request
    if not per:
        return None
    _,cores=row_major_workers(grid.x,per*count,grouped=True)
    outs=[ttnn.allocate_tensor_on_device((1,1,first.H,first.s),ttnn.bfloat16,ttnn.TILE_LAYOUT,
                                          first.device,ttnn.DRAM_MEMORY_CONFIG) for _ in items]
    descriptor=first.descriptor(*sources,outs[0])
    rd,wr,compute=descriptor.kernels
    # Each descriptor encodes [tiles, workers, grid width] at a different offset.
    for kernel,index in ((rd,6),(wr,2),(compute,4)):
        args=list(kernel.compile_time_args)
        if (args[index-1],args[index],args[index+1])!=(first.n_tiles,first.n_cores,first.grid_x):
            raise ValueError("Unexpected RelBias work-partition arguments")
        args[index]=per
        kernel.compile_time_args=args
        kernel.core_ranges=cores
        kernel.defines=[*kernel.defines,("RELBIAS_GROUP_REQUESTS","1")]
    tensors=[x for _,*source in items for x in source]
    rd.common_runtime_args=[x.buffer_address() for x in tensors]
    wr.common_runtime_args=[x.buffer_address() for x in outs]
    buffers=[ttnn.CBDescriptor(total_size=cb.total_size,core_ranges=cores,
                               format_descriptors=list(cb.format_descriptors)) for cb in descriptor.cbs]
    ttnn.generic_op([*tensors,*outs],ttnn.ProgramDescriptor(kernels=[rd,wr,compute],cbs=buffers))
    return outs
