# SPDX-License-Identifier: MIT
"""Read the rank-64 controller once per group of output columns in prefill."""
from .worker_grid import prompt_kernels, kernel_path, row_major_workers


def project(g, wf, wm, h, m, ck, columns, *, direct=True, local=False):
    import os
    import ttnn
    from .headrows import NUM_CBS
    from .rownorm import _vector_unpack_mode

    rows, width = tuple(h.shape)[-2:]
    if (width != 2304 or rows % 32 or columns not in (2, 3, 4, 6, 8, 12, 18, 24)
            or tuple(g.shape) != (1, 1, rows, 64) or tuple(m.shape) != tuple(h.shape)
            or any(t.dtype != ttnn.float32 for t in (g, h, m)) or any(
                tuple(t.shape) != (1, 1, 64, width) or t.dtype != ttnn.bfloat16 for t in (wf, wm))):
        raise ValueError("Expected FP32 rows, rank-64 controller and lossless BF16 weights")
    device = h.device()
    output_memory = ttnn.L1_MEMORY_CONFIG if local else ttnn.DRAM_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(h.shape, ttnn.float32, ttnn.TILE_LAYOUT, device, output_memory)
    grid = device.compute_with_storage_grid_size()
    plan = os.getenv("INKLING_BLEND_SWEEP", "0")
    sweep = (local and direct and plan in ("tile", "1") and (grid.x, grid.y) == (11, 10)
             and rows in (512, 1024, 1536, 2048, 3072, 4096, 4224, 8192))
    if sweep and columns == 3 and plan == "1":
        if h.memory_config() == ttnn.L1_MEMORY_CONFIG or rows == 512:
            columns = 2
        elif rows == 8192:
            columns = 6
    rt, ct = rows // 32, width // 32
    groups = ct // columns
    bands = min(rt, (grid.x * grid.y) // groups)
    if not bands:
        raise ValueError("Too few workers for the requested projection strip")
    # Skip idle replicas when a smaller grid has the same maximum job count.
    jobs = -(-rt // bands)
    bands = -(-rt // jobs)
    coords, cores = row_major_workers(grid.x, bands * groups, grouped=True)
    tasks = [(c, [i % groups * columns, (i // groups) * rt // bands, (i // groups + 1) * rt // bands])
             for i, c in enumerate(coords)]
    inputs = [g, wf, wm, h, m]
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    cfg.math_fidelity = ck.math_fidelity
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
    for cb in (3, 4):
        modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)

    def kernel(name, config, tensors):
        ctargs = [columns, ct] + [item for t in tensors for item in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        return prompt_kernels(rows, "message", kernel_source=kernel_path(__file__, name), config=config, core_ranges=cores,
                                     compile_time_args=ctargs, runtime_args=tasks,
                                     common_runtime_args=[t.buffer_address() for t in tensors],
                                     defines=([("GATE_DIRECT", "1"), ("INK_SWEEP", str(int(sweep)))] if direct else []))

    kernels = [*kernel("read.cpp", ttnn.ReaderConfigDescriptor(), inputs),
               *kernel("compute.cpp", cfg, []),
               *kernel("write.cpp", ttnn.WriterConfigDescriptor(), [out])]
    buffers = []
    for i, size in ((0, 6), (1, 4*columns), (2, 2*columns), (3, 4*columns), (4, 2)):
        tile = 2048 if i == 1 else 4096
        fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16 if i == 1 else ttnn.float32,
                                       page_size=tile)
        buffers.append(ttnn.CBDescriptor(core_ranges=cores, total_size=tile*size, format_descriptors=[fmt]))
    ttnn.generic_op([*inputs, out], ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers))
    return out
