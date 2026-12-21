"""Pack the two narrow projection inputs for independent compact decode requests."""
from pathlib import Path

import ttnn

from .worker_grid import row_major_workers


def gather(keys, values, memory=None):
    count = len(keys)
    if count not in (2, 4, 8) or len(values) != count:
        raise ValueError("K/V packing needs two, four or eight independent pairs")
    device = keys[0].device()
    for rows in (keys, values):
        source = rows[0]
        for row in rows:
            if (tuple(row.shape) != (1, 1, 1, 2304) or row.dtype != ttnn.bfloat16
                    or row.layout != ttnn.TILE_LAYOUT or row.is_sharded()
                    or row.memory_config() != source.memory_config()):
                raise ValueError("K/V sources must be matching BF16 interleaved rows")
    if memory is None:
        memory = ttnn.L1_MEMORY_CONFIG
    outputs = [ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, 32, 2304)), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                              device, memory) for _ in range(2)]
    grid = device.compute_with_storage_grid_size()
    workers = min(72, grid.x * grid.y)
    _, cores = row_major_workers(grid.x, workers, grouped=True)
    acc = lambda tensor: list(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    args = [count, grid.x, workers, *acc(keys[0]), *acc(values[0]), *acc(outputs[0])]
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(Path(__file__).with_suffix("") / "gather.cpp"),
        core_ranges=cores, config=ttnn.ReaderConfigDescriptor(), compile_time_args=args,
        common_runtime_args=[row.buffer_address() for row in (*keys, *values, *outputs)])
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)
    scratch = ttnn.CBDescriptor(total_size=4096, core_ranges=cores, format_descriptors=[fmt])
    ttnn.generic_op([*keys, *values, *outputs], ttnn.ProgramDescriptor(kernels=[kernel], cbs=[scratch]))
    return outputs


def project(attn, keys, values, spans, memory=None):
    if spans not in (2, 4):
        raise ValueError("The packed K/V reader supports two or four spans")
    pk, pv = gather(keys, values, memory)
    return (attn.rp_k.request_rows(keys, attn.weights.wk, packed=pk, spans=spans),
            attn.rp_v.request_rows(values, attn.weights.wv, packed=pv, spans=spans))
