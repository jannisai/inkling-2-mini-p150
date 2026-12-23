# SPDX-License-Identifier: MIT
"""Write block-float cache rows in place on Blackhole.

Each work item is two neighbouring KV heads at one of four 32-column
offsets. A worker fills a temporary BF16 tile with one row per head
and time position. The packer assigns independent exponents to the two
16-value faces in each row. This lets the writer transfer just the new
mantissas and update the 64-byte header of each touched cache tile.

The caller supplies the same validated, ordered and page-disjoint groups
as kv_tiles.write. A work item never straddles workers. This bounds the
scratch buffers and avoids racing header updates when a trace crosses a
page boundary. A larger group falls back to the original tile update.
"""

from pathlib import Path


def work_split(capacity, lengths):
    # Sixteen pairs fit in one tile. The largest worker owns ceil(16/workers).
    if not lengths or not all(1 <= n <= 8 for n in lengths):
        return None
    workers = min(16, capacity // (2 * len(lengths)))
    if workers < 1 or ((16 + workers - 1) // workers) * max(lengths) > 16:
        return None
    return tuple((16 * w // workers, 16 * (w + 1) // workers) for w in range(workers))


def launch(groups):
    import ttnn
    import os
    from .worker_grid import routed_worker_ranges
    from .kv_tiles import _accessor, tile_bytes

    setting = os.getenv('INKLING_KV_DECODE_ROUND', 'stock')
    form={'stock':0, 'peak':1, 'best':2}[setting]
    k0, v0, first = groups[0]
    if any(t.dtype not in (ttnn.bfloat8_b, ttnn.bfloat4_b) for t in (k0, v0)):
        return False
    grid = k0.device().compute_with_storage_grid_size()
    pieces = work_split(grid.x * grid.y, [len(rows) for _, _, rows in groups])
    if not pieces:
        return False
    read, write, pack, tensors, coords = [], [], [], [], []
    for k, v, rows in groups:
        tensors.extend([k, v])
        for record in rows:
            tensors.extend(record)
        for kind, cache in enumerate((k, v)):
            addrs = [record[i].buffer_address() for record in rows for i in (kind, 2, 3)]
            # Keep the runtime argument count stable across cached programs.
            addrs += [0] * (24 - len(addrs))
            for lo, hi in pieces:
                i = len(coords)
                c = ttnn.CoreCoord(i % grid.x, i // grid.x)
                coords.append(c)
                method = form if cache.dtype == ttnn.bfloat4_b else 0
                pack.append((c, [kind,method]))
                read.append((c, [kind, len(rows), lo, hi - lo, *addrs, method]))
                write.append((c, [kind, cache.buffer_address(), len(rows), lo, hi - lo]))
    cores = routed_worker_ranges(coords, True)

    def buffer(i, size, fmt):
        desc = ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=size)
        return ttnn.CBDescriptor(core_ranges=cores, total_size=size, format_descriptors=[desc])

    buffers = [
        buffer(0, 2048, ttnn.bfloat16),
        buffer(1, tile_bytes(k0.dtype), k0.dtype),
        buffer(5, tile_bytes(v0.dtype), v0.dtype),
        *[buffer(i, size, ttnn.uint32) for i, size in ((2, 64), (3, 1024), (4, 2048), (6, 1024))],
    ]

    def kernel(name, config, ct, rt):
        return ttnn.KernelDescriptor(
            kernel_source=str(Path(__file__).with_suffix("") / (name + ".cpp")),
            core_ranges=cores,
            config=config,
            compile_time_args=ct,
            runtime_args=rt,
        )

    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.dst_full_sync_en = True
    cfg.math_approx_mode = False
    tile_shapes = [tile_bytes(k0.dtype), tile_bytes(v0.dtype)]
    kernels = [
        kernel(
            "read",
            ttnn.ReaderConfigDescriptor(),
            [u for i in (3, 2, 0, 1) for u in _accessor(first[0][i])],
            read,
        ),
        kernel("write", ttnn.WriterConfigDescriptor(), tile_shapes + _accessor(k0) + _accessor(v0), write),
        kernel("pack", cfg, [], pack),
    ]
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers))
    return True
