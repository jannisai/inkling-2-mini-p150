# SPDX-License-Identifier: MIT
"""Run stock sliding SDPA for independent private slots on disjoint Tensix workers."""
from functools import lru_cache
from pathlib import Path

import ttnn

_DIRECTORY = Path(__file__).with_suffix("")


@lru_cache(maxsize=32)
def configs(width, grid_x, grid_y, q_chunk, k_chunk, workers=None):
    # Each slot uses eight KV heads. Giving it a partial head group only reserves idle cores. Two to eight slots:
    # on the P150's 110 workers 48, 32, 24, 16, 16, 8 and 8 workers each.
    workers = workers or (grid_x*grid_y//width//8*8)
    if not 2 <= width <= 8 or workers < 8 or workers % 8 or width*workers > grid_x*grid_y:
        raise ValueError("Need disjoint whole KV head groups on the available worker grid")
    result = []
    for slot in range(width):
        start = slot*workers
        stop = start+workers
        ranges = []
        while start < stop:
            y, x = divmod(start,grid_x)
            count = min(stop-start, grid_x-x)
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(x,y),ttnn.CoreCoord(x+count-1,y)))
            start += count
        result.append(ttnn.SDPAProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(8,workers//8),
                    sub_core_grids=ttnn.CoreRangeSet(ranges), q_chunk_size=q_chunk, k_chunk_size=k_chunk,
                    exp_approx_mode=False))
    return result


def attend_many(rows, config, compute, scale, *, merged=True, workers=None, bound=False):
    from .band_sdpa.native import ink_cut

    dev = rows[0][0].device()
    grid = dev.compute_with_storage_grid_size()
    programs = configs(len(rows),grid.x,grid.y,config.decode_q_chunk_size,config.decode_k_chunk_size,workers)
    outputs, descriptors, tensors = [], [], []
    for row, program in zip(rows, programs, strict=True):
        q, k, v, position, pages, mask, sink = row
        if (tuple(q.shape) != (1,1,24,128) or not q.is_sharded() or q.dtype != ttnn.bfloat16
                or tuple(k.shape) != tuple(v.shape) or tuple(k.shape)[1:] != (8,64,128)
                or tuple(mask.shape) != (1,1,24,k.shape[0]*64) or tuple(sink.shape) != (24,1)):
            raise ValueError("Unsupported private sliding-attention geometry")
        shards = q.memory_config().shard_spec.grid
        if shards.num_cores() != 1:
            raise ValueError("Each head row must reside on one producer core")
        source = dev.worker_core_from_logical_core(shards.ranges()[0].start)
        out = ttnn.allocate_tensor_on_device(q.shape,q.dtype,q.layout,dev,ttnn.DRAM_MEMORY_CONFIG)
        descriptor = ink_cut.position_bounded_decode(*row,out,program,compute,scale,str(_DIRECTORY),False,0)
        kernels = descriptor.kernels
        for kernel in kernels:
            defines = list(kernel.defines)
            if bound:
                defines.append(("INKLING_WINDOW_LIVE_PAGES", "1"))
            if Path(kernel.kernel_source).name == "reader_decode_all.cpp":
                defines.extend([("INKLING_Q_NOC_X",str(source.x)),("INKLING_Q_NOC_Y",str(source.y))])
            kernel.defines = defines
        descriptor.kernels = kernels
        if merged:
            descriptors.append(descriptor)
            tensors.extend([*row,out])
        else:
            ttnn.generic_op([*row,out],descriptor)
        outputs.append(out)
    if merged:
        ttnn.generic_op(tensors,ttnn.merge_program_descriptors(descriptors))
    return outputs
