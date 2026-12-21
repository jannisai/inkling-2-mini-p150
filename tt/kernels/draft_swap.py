# SPDX-License-Identifier: MIT
"""Move two physical slots of a packed draft without changing its traced addresses.

The interleaved BF16 K/V tensors have one contiguous page range per slot.
The last feature rows share the top half of the same 72 tiles. Each tile
has one owner, so this program also handles those rows without atomics.
Original to this port.
"""

from pathlib import Path

import ttnn

from .worker_grid import row_major_workers


def swap(draft, a, b):
    size = draft.batch
    if not (0 <= a < size and 0 <= b < size <= 16) or a == b:
        raise ValueError("Expected two distinct draft slots in the first 16 rows")
    last = draft.last
    if tuple(last.shape) != (1, 1, size, 2304) or last.buffer_num_pages() != 72:
        raise ValueError("Unexpected packed draft feature layout")

    def address(t):
        mc = t.memory_config()
        if (
            t.dtype != ttnn.bfloat16
            or t.layout != ttnn.TILE_LAYOUT
            or t.buffer_page_size() != 2048
            or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
            or mc.buffer_type != ttnn.BufferType.DRAM
        ):
            raise ValueError("Draft slot exchange needs interleaved BF16 tiles in DRAM")
        return t.buffer_address()

    args = [a, b, address(last)]
    seen = set()
    for cache in (draft.kv, draft.prefix_kv or ()):
        for pair in cache:
            for t in pair:
                pages, remainder = divmod(t.buffer_num_pages(), size)
                if t.shape[0] != size or remainder:
                    raise ValueError("Each draft slot needs a whole number of tiles")
                at = address(t)
                if at not in seen:
                    args.extend((at, pages))
                    seen.add(at)
    grid = last.device().compute_with_storage_grid_size()
    workers = min(72, grid.x * grid.y)
    coords, cores = row_major_workers(grid.x, workers, grouped=True)
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(Path(__file__).with_suffix("") / "swap.cpp"),
        core_ranges=cores,
        compile_time_args=[workers, (len(args) - 3) // 2],
        runtime_args=[(c, [i] + args) for i, c in enumerate(coords)],
        config=ttnn.WriterConfigDescriptor(),
    )
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=65536)
    cb = ttnn.CBDescriptor(total_size=65536, core_ranges=cores, format_descriptors=[fmt])
    ttnn.generic_op([draft.kv[0][0], last], ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb]))
