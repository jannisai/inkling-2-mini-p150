"""Expand relative-position logits by direct indexing for a contiguous prefill query chunk."""
from pathlib import Path

import ttnn
from .worker_grid import row_major_workers


def bias_rows(rl, position, keys, *, match_stock=True, window=None):
    queries, heads, extent = rl.shape
    assert 0 <= position and position + queries <= keys
    assert keys % 32 == 0 and extent % 32 == 0 and rl.dtype == ttnn.float32
    device = rl.device()
    source = ttnn.to_layout(rl, ttnn.ROW_MAJOR_LAYOUT)
    output = ttnn.allocate_tensor_on_device(ttnn.Shape((heads, queries, keys)), ttnn.float32,
                                            ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    grid = device.compute_with_storage_grid_size()
    rows = queries * heads
    workers = min(grid.x * grid.y, rows)
    coordinates, cores = row_major_workers(grid.x, workers)
    args = [(c, [source.buffer_address(), output.buffer_address(), position,
                 i*rows//workers, (i+1)*rows//workers]) for i,c in enumerate(coordinates)]
    ct = [extent, keys, heads, queries, int(match_stock), 0 if window is None else window + 1]
    for tensor in (source, output):
        ct.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    kernel = ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix("") / "rows.cpp"),
                                   core_ranges=cores, runtime_args=args, compile_time_args=ct,
                                   config=ttnn.ReaderConfigDescriptor())
    def scratch(index, elements):
        size = elements * 4
        return ttnn.CBDescriptor(total_size=size, core_ranges=cores,
                                 format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index,
                                     data_format=ttnn.float32, page_size=size)])
    desc = ttnn.ProgramDescriptor(kernels=[kernel], cbs=[scratch(0, extent), scratch(1, keys)])
    ttnn.generic_op([source, output], desc)
    return ttnn.to_layout(output, ttnn.TILE_LAYOUT)


def sdpa_mask(table, sinks, first, count, offset, keys, window, dummy, *, band=False):
    """Write the BF16 tiles consumed by SDPA, including one live sink in its prefix."""
    _, heads, extent = table.shape
    if (first % 32 or count % 32 or dummy % 32 or keys % 32 or first+count > table.shape[0]
            or table.dtype != ttnn.float32 or sinks.dtype != ttnn.float32):
        raise ValueError("Expected aligned FP32 relative rows and sink scores")
    device = table.device()
    columns = extent + 4*32 if band else keys + dummy
    output = ttnn.allocate_tensor_on_device((1, heads, count, columns), ttnn.bfloat16,
                                            ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    jobs = heads * (count // 32)
    grid = device.compute_with_storage_grid_size()
    workers = min(jobs, grid.x * grid.y)
    coords, cores = row_major_workers(grid.x, workers)
    ct = [heads, extent, count // 32, columns // 32, dummy, window]
    for t in (table, sinks, output):
        ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    runtime = [(c, [table.buffer_address(), sinks.buffer_address(), output.buffer_address(),
                    first, offset, i, workers]) for i,c in enumerate(coords)]
    kernel = ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix("") / "sdpa_mask.cpp"),
                                   core_ranges=cores, config=ttnn.ReaderConfigDescriptor(),
                                   defines=[("COMPACT_BAND", "1")] if band else [],
                                   compile_time_args=ct, runtime_args=runtime)
    buffers = []
    for idx,size in ((0, 32*extent*4), (1, 32*((heads*4+63)//64)*64), (2, 4*2048)):
        fmt=ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.uint32, page_size=size)
        buffers.append(ttnn.CBDescriptor(total_size=size,core_ranges=cores,format_descriptors=[fmt]))
    ttnn.generic_op([table,sinks,output],ttnn.ProgramDescriptor(kernels=[kernel],cbs=buffers))
    return output
