# SPDX-License-Identifier: MIT
"""Exchange the contents of pairs of device tensors, page by page (INKLING_STREAM_COMPACT, tt/multi_stream.py).

Both tensors of a pair lie interleaved in DRAM with the same page size and page count. The pages are read into a
worker's SRAM and written to the other tensor, as bytes: any data format, nothing computed. One program swaps up to
WORKERS * ITEMS pieces of CHUNK pages; every worker has the same argument count, so the program is built once.
Original to this repository."""
from pathlib import Path

SIDE = 32 * 1024              # bytes per side of a round: 8 float32 tiles, 16 bf16, 30 bfp8, 56 bfp4
CHUNK = 256                   # pages per item
ITEMS = 48                    # items per worker and program (1 + 5 * ITEMS runtime arguments)
WORKERS = 64


def items(pairs):
    """(A address, B address, page bytes, first page, pages) pieces of every pair; pairs of one tensor are left out."""
    out = []
    for a, b in pairs:
        if a.buffer_address() == b.buffer_address():
            continue
        page, pages = a.buffer_page_size(), a.buffer_num_pages()
        if (page, pages) != (b.buffer_page_size(), b.buffer_num_pages()):
            raise ValueError(f"page_swap: {page} B x {pages} pages against {b.buffer_page_size()} B x "
                             f"{b.buffer_num_pages()} pages")
        if page > SIDE or page % 16:
            raise ValueError(f"page_swap: pages of {page} B")
        for first in range(0, pages, CHUNK):
            out.append((a.buffer_address(), b.buffer_address(), page, first, min(CHUNK, pages - first)))
    return out


def plan(pieces, workers, per_worker):
    """Programs of per-worker argument lists: piece i of a program goes to worker i % workers."""
    programs = []
    for start in range(0, len(pieces), workers * per_worker):
        batch = pieces[start:start + workers * per_worker]
        lists = []
        for w in range(workers):
            mine = batch[w::workers]
            args = [len(mine)] + [x for piece in mine for x in piece]
            lists.append(args + [0] * (1 + 5 * per_worker - len(args)))
        programs.append(lists)
    return programs


def warm(device):
    """Register the exchange before capturing persistent traces."""
    import torch
    import ttnn
    pair = [ttnn.from_torch(torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                            device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for _ in range(2)]
    swap([tuple(pair)])
    ttnn.synchronize_device(device)
    for t in pair:
        ttnn.deallocate(t)


def swap(pairs, *, copy_only=False):
    """Exchange interleaved DRAM buffers, or copy A to B. Return the program count."""
    import ttnn
    from .worker_grid import row_major_workers

    pairs = [(a, b) for a, b in pairs]
    for a, b in pairs:
        for t in (a, b):
            mc = t.memory_config()
            if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
                raise ValueError(f"page_swap takes DRAM interleaved tensors, not {mc}")
    pieces = items(pairs)
    if not pieces:
        return 0
    device = pairs[0][0].device()
    grid = device.compute_with_storage_grid_size()
    workers = min(WORKERS, grid.x * grid.y)
    coords, cores = row_major_workers(grid.x, workers, grouped=True)
    source = str(Path(__file__).with_suffix("") / "swap.cpp")
    anchor = next((a, b) for a, b in pairs if a.buffer_address() != b.buffer_address())
    programs = plan(pieces, workers, ITEMS)
    for lists in programs:
        kernel = ttnn.KernelDescriptor(
            kernel_source=source, core_ranges=cores, compile_time_args=[SIDE, ITEMS],
            runtime_args=[(c, args) for c, args in zip(coords, lists)], config=ttnn.WriterConfigDescriptor(),
            defines=[("PAGE_COPY_ONLY", "1")] if copy_only else [])
        fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=2 * SIDE)
        cb = ttnn.CBDescriptor(total_size=2 * SIDE, core_ranges=cores, format_descriptors=[fmt])
        ttnn.generic_op(list(anchor), ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb]))
    return len(programs)
