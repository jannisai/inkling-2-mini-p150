"""Original route planning and BF16 row movement for the stock indexed TTNN matmul."""
import os

import ttnn
from .worker_grid import kernel_path


def buffer(device, shape, dtype):
    return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.ROW_MAJOR_LAYOUT,
                                          device, ttnn.DRAM_MEMORY_CONFIG)


def launch(name, tensors, constants, coords, extra, scratch, *, counters=0):
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
    ct = list(constants)
    for tensor in tensors:
        ct.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    addresses = [tensor.buffer_address() for tensor in tensors]
    kernel = ttnn.KernelDescriptor(kernel_source=kernel_path(__file__, name + ".cpp"),
                                   core_ranges=cores, compile_time_args=ct,
                                   runtime_args=[(c, addresses + args) for c, args in zip(coords, extra)],
                                   config=ttnn.ReaderConfigDescriptor())
    cbs = []
    for index, (size, page) in enumerate(scratch):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.uint32, page_size=page)
        cbs.append(ttnn.CBDescriptor(total_size=size, core_ranges=cores, format_descriptors=[fmt]))
    sem = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in range(counters)]
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=[kernel], cbs=cbs, semaphores=sem))


def gather_scores(scores, ids, tokens):
    device = scores.device()
    groups = tokens // 8
    scores = ttnn.reshape(ttnn.to_layout(scores, ttnn.ROW_MAJOR_LAYOUT), (tokens, 128))
    ids = ttnn.reshape(ttnn.to_layout(ids, ttnn.ROW_MAJOR_LAYOUT), (groups, 64))
    selected = buffer(device, (groups, 64), ttnn.float32)
    grid = device.compute_with_storage_grid_size()
    count = min(groups, grid.x * grid.y)
    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(count)]
    launch("gather_scores", [scores, ids, selected], [0xffffc000], coords,
           [[i*groups//count, (i+1)*groups//count] for i in range(count)], [(4096,512), (256,256)])
    return ttnn.to_layout(ttnn.reshape(selected, (1, 1, tokens, 8)), ttnn.TILE_LAYOUT)


def plan_chunk_size(tokens, workers):
    """Rows owned by one histogram worker, or zero when no even partition fits."""
    if tokens % 32:
        return 0
    chunk = 32
    while tokens//chunk > workers and tokens%(2*chunk) == 0:
        chunk *= 2
    return chunk if tokens//chunk <= workers else 0


def make_plan(ids, weights, tokens, rows_per_block, *, compact=False, active_count=None):
    """Each expert needs at most rows_per_block-1 padding rows, even under skewed routing."""
    device = ids.device()
    wave = 128
    upper = (tokens * 8 + 128 * (rows_per_block - 1)) // rows_per_block
    blocks = (upper + wave - 1) // wave * wave
    ids = ttnn.reshape(ttnn.to_layout(ids, ttnn.ROW_MAJOR_LAYOUT), (tokens // 8, 64))
    weight_shape = (tokens // 8, 64) if compact else (tokens, 128)
    weights = ttnn.reshape(ttnn.to_layout(weights, ttnn.ROW_MAJOR_LAYOUT), weight_shape)
    dest = buffer(device, (tokens // 8, 64), ttnn.uint32)
    labels = buffer(device, (blocks // wave, wave), ttnn.uint16)
    scales = buffer(device, (8, tokens), ttnn.float32)
    if compact and tokens % 32 == 0 and os.getenv("INKLING_PARALLEL_PLAN") == "1":
        grid = device.compute_with_storage_grid_size()
        chunk = plan_chunk_size(tokens,grid.x*grid.y)
        if chunk:
            count = tokens//chunk
            coords = [ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(count)]
            tasks = [[i] for i in range(count)]
            hist = buffer(device, (count,128), ttnn.uint32)
            launch("count_chunks", [ids,hist], [chunk], coords, tasks, [(chunk*32,256),(512,512)])
            metadata = [ids,weights,hist,dest,labels,scales]
            # Keep the descriptor and task argument at a fixed position in both variants.
            metadata.append(active_count if active_count is not None else hist)
            launch("chunk_plan", metadata,
                   [chunk,count,rows_per_block,blocks,wave,int(active_count is not None)], coords,tasks,
                   [(chunk*32,256),(chunk*32,256),(count*512,512),
                    (blocks*2,wave*2),(chunk*32,chunk*4)])
            return dest, labels, scales, blocks
    if active_count is not None:
        raise ValueError("Live group counts require the compact parallel route plan")
    launch("plan", [ids, weights, dest, labels, scales], [tokens, rows_per_block, blocks, wave, int(compact)],
           [ttnn.CoreCoord(0, 0)], [[]], [(tokens*32, 256), (blocks*2, wave*2),
                                          (tokens*32, tokens*4), (4096, 512)])
    return dest, labels, scales, blocks


def source_rows(dest, tokens, output_rows):
    """Map each padded expert row back to its original token, with tokens as the zero sentinel."""
    device = dest.device()
    groups = output_rows // 32
    inverse = buffer(device, (groups, 32), ttnn.uint32)
    grid = device.compute_with_storage_grid_size()
    mode = os.getenv("INKLING_ROUTER_SCATTER")
    scatter = mode == "1" or (mode == "long" and tokens >= 1024)
    if (scatter and 32 <= tokens <= 16384
            and tokens % 8 == 0 and output_rows % 32 == 0 and 0 < groups <= 8192
            and tuple(dest.shape) == (tokens//8, 64) and dest.dtype == ttnn.uint32
            and dest.layout == ttnn.ROW_MAJOR_LAYOUT and grid.x * grid.y >= 64):
        workers = min(tokens // 8, 64)
        coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(workers)]
        xy = [device.worker_core_from_logical_core(c) for c in coords]
        packed = [c.x + (c.y << 8) for c in xy]
        in_pages = (tokens//8 + workers - 1) // workers
        out_pages = (groups + workers - 1) // workers
        launch("scatter", [dest, inverse], [tokens, groups, workers], coords,
               [[i, *packed] for i in range(workers)],
               [(in_pages*256, 256), (out_pages*128, 128), (in_pages*4096, 4096)], counters=2)
        return inverse
    workers = min(groups, grid.x * grid.y)
    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(workers)]
    ranges = [[i * groups // workers, (i + 1) * groups // workers] for i in range(workers)]
    launch("inverse", [dest, inverse], [tokens], coords, ranges,
           [(tokens * 32, 256), ((groups + workers - 1) // workers * 128, 128)])
    return inverse


def move_rows(x, dest, tokens, output_rows, *, restore=False, out=None):
    if not restore and os.getenv("INKLING_TILED_EXPERT_PACK") == "1":
        from .tiled_expert_pack import pack
        return pack(x, dest, tokens, output_rows, out=out)
    width = x.shape[-1]
    device = x.device()
    x = ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), (-1, width))
    out = buffer(device, (output_rows, width), ttnn.bfloat16)
    grid = device.compute_with_storage_grid_size()
    count = min(tokens, grid.x * grid.y)
    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(count)]
    slices = [[i*tokens//count, (i+1)*tokens//count] for i in range(count)]
    size = width * 2
    if not restore:
        # v0.80 ttnn.zeros builds the full buffer on the host and transfers it.
        # Keep the initialization on the device, including empty and partially filled blocks.
        ranges = [[i*output_rows//count, (i+1)*output_rows//count] for i in range(count)]
        launch("zero", [dest, out], [size], coords, ranges, [(size, size)])
    launch("restore" if restore else "pack", [x, dest, out], [size, tokens if restore else 8],
           coords, slices, [(size * 8, size), (256, 256)])
    return ttnn.to_layout(out, ttnn.TILE_LAYOUT)
