"""Mix normalized residual states. Each request has its own group of reduction workers."""
import os
from pathlib import Path

import ttnn

from .headrows import NUM_CBS, f32_bits
from .rownorm import _vector_unpack_mode
from .worker_grid import decode_workers


def mix(entries, query, scale, config, *, shards=24):
    return mix_many([entries], query, scale, config, shards=shards)[0]


def mix_many(banks, query, scale, config, *, shards):
    if not banks or not banks[0]:
        raise ValueError("Residual mixing needs at least one state for each request")
    depth = len(banks[0])
    first = banks[0][0]
    width = first.shape[-1]
    queries = query.shape[-1]
    device = query.device()
    grid = device.compute_with_storage_grid_size()
    workers = shards * len(banks)
    if (not 1 <= depth <= 32 or not 1 <= queries <= 16 or shards < 1
            or width % (32 * shards) or workers > grid.x * grid.y
            or any(len(bank) != depth for bank in banks)):
        raise ValueError("Unsupported depth or shard geometry for residual mixing")
    span = width // (32 * shards)
    coords, cores = decode_workers(grid.x, workers)
    outputs, reads, writes, ranks = [], [], [], []
    for index, entries in enumerate(banks):
        group = coords[index * shards:(index + 1) * shards]
        destinations = []
        for core in group:
            physical = device.worker_core_from_logical_core(core)
            destinations.extend((physical.x, physical.y))
        rows = [ttnn.allocate_tensor_on_device(first.shape, ttnn.float32, ttnn.TILE_LAYOUT,
                                               device, first.memory_config()) for _ in range(queries)]
        outputs.append(rows)
        states = [row.buffer_address() for row in entries]
        results = [row.buffer_address() for row in rows]
        for rank, core in enumerate(group):
            reads.append((core, [rank, query.buffer_address(), *states]))
            writes.append((core, [rank, *destinations, *results]))
            ranks.append((core, [rank]))

    def accessor(tensor):
        return list(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())

    compact_scores = os.getenv("INKLING_BANK_SCORE_SPAN", "0")
    if compact_scores not in ("0", "broadcast", "both"):
        raise ValueError("INKLING_BANK_SCORE_SPAN must be 0, broadcast or both")

    def kernel(name, config, constants, runtime):
        defines = [("BANK_PREFILL_MASK", "1")] if os.getenv("INKLING_BANK_PREFILL_MASK") == "1" else []
        if queries > 1 and os.getenv("INKLING_BANK_QUERY_TILE") == "1":
            defines.append(("BANK_QUERY_TILE", "1"))
        if name == "write.cpp" and compact_scores != "0":
            defines.append(("BANK_SCORE_DEPTH", str(depth)))
            if compact_scores == "both":
                defines.append(("BANK_PARTIAL_SPAN", "1"))
        return ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix('') / name),
                                     config=config, core_ranges=cores, compile_time_args=constants,
                                     runtime_args=runtime, defines=defines)

    cfg = ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    cfg.math_fidelity = config.math_fidelity
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
    for cb in (0, 3, 4, 7, 10):
        modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)
    kernels = [
        kernel("read.cpp", ttnn.ReaderConfigDescriptor(), [depth, queries, span, *accessor(query), *accessor(first)], reads),
        kernel("math.cpp", cfg, [queries, span, shards, f32_bits(scale)], ranks),
        kernel("write.cpp", ttnn.WriterConfigDescriptor(), [queries, span, shards, *accessor(outputs[0][0])], writes),
    ]
    semaphores = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in range(2)]
    buffers = []
    for cb, pages in [(0,1),(1,span),(2,span),(3,1),(4,1),(5,1),(7,1),(8,span),(9,1),(10,shards),(11,1),(12,1)]:
        fmt = ttnn.CBFormatDescriptor(buffer_index=cb, data_format=ttnn.float32, page_size=4096)
        buffers.append(ttnn.CBDescriptor(total_size=4096 * pages, core_ranges=cores, format_descriptors=[fmt]))
    tensors = [state for entries in banks for state in entries] + [query] + [row for group in outputs for row in group]
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers, semaphores=semaphores))
    return outputs
