# SPDX-License-Identifier: MIT
"""One worker per decode token, with the existing exact RMS compute and output layout."""
from pathlib import Path

from .rownorm import CB_X, CB_W, CB_STAT, CB_OUT, f32_bits
from .worker_grid import decode_workers


def embed_many(slots, tokens):
    """Return the normalized FP32 rows or None if the standard path is required."""
    import ttnn

    if not 2 <= len(tokens) <= 32 or len(tokens) != len(slots):
        return None
    table = slots[0].embed_weight
    norm = slots[0].embed_norm._rownorm
    device = table.device()
    dram = ttnn.DRAM_MEMORY_CONFIG
    if (norm is None or norm.D != 2304 or not norm.weighted or table.layout != ttnn.ROW_MAJOR_LAYOUT
            or len(table.shape) != 2 or table.shape[-1] != norm.D or table.dtype != ttnn.bfloat16
            or table.memory_config() != dram or norm.w.memory_config() != dram):
        return None
    if any(s.embed_weight is not table or s.embed_norm is not slots[0].embed_norm for s in slots):
        return None
    if any(t.dtype != ttnn.uint32 or tuple(t.shape) != (1, 1) or t.layout != ttnn.ROW_MAJOR_LAYOUT
           or t.memory_config() != dram or t.device() != device for t in tokens):
        return None
    grid = device.compute_with_storage_grid_size()
    if len(tokens) > grid.x * grid.y:
        return None
    coords, cores = decode_workers(grid.x, len(tokens))
    outputs = [ttnn.allocate_tensor_on_device((1, 1, 1, norm.D), ttnn.float32, ttnn.TILE_LAYOUT, device, dram)
               for _ in tokens]

    def kernel(file, config, args, runtime):
        return ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_name("rownorm") / file),
                                     core_ranges=cores, config=config, compile_time_args=args,
                                     runtime_args=runtime, defines=norm.defines)

    def accessor(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    reader = kernel("embedding.cpp", ttnn.ReaderConfigDescriptor(),
                    [CB_X, CB_W, norm.D, table.shape[0], *accessor(tokens[0]), *accessor(table), *accessor(norm.w)],
                    [(c, [t.buffer_address(), table.buffer_address(), norm.w.buffer_address()])
                     for c, t in zip(coords, tokens)])
    compute = kernel("compute.cpp", norm.compute_cfg,
                     [CB_X, CB_W, CB_STAT, CB_OUT, norm.n, f32_bits(1 / norm.D), f32_bits(norm.eps)], [])
    writer = kernel("writer.cpp", ttnn.WriterConfigDescriptor(), [CB_OUT, norm.D, *accessor(outputs[0])],
                    [(c, [t.buffer_address()]) for c, t in zip(coords, outputs)])
    cbs = []
    for idx in (CB_X, CB_W, CB_STAT, CB_OUT):
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.float32, page_size=4096)
        cbs.append(ttnn.CBDescriptor(total_size=4096 * (1 if idx == CB_STAT else norm.n),
                                     core_ranges=cores, format_descriptors=[fmt]))
    ttnn.generic_op([*tokens, table, norm.w, *outputs],
                    ttnn.ProgramDescriptor(kernels=[reader, writer, compute], cbs=cbs))
    return outputs
