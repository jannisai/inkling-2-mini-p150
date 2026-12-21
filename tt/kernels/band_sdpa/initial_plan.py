# SPDX-License-Identifier: Apache-2.0
"""Column assignments for an initial attention query chunk."""


def bands_for_prefix(rows, heads, cols, strip, workers, fold=1):
    """Split each column range among workers in proportion to its reachable rows.

    The first column holds the sink. Relative lag L uses column L+1.
    The two final columns encode far and invalid keys. On the first chunk
    a query at tile r cannot have a relative lag greater than r.
    """
    import heapq

    if fold < 1 or rows % fold:
        raise ValueError("Folded queries must form complete groups within each head")
    bands = []
    for col in range(0, cols, strip):
        skip = 0 if col == 0 or col + strip > cols-2 else (col-1)//fold
        live = rows//fold - skip
        if live > 0:
            bands.append([col, skip, heads*live, 1])
    # One worker per active range, then assign the longest remaining jobs.
    heap = [(-b[2], i) for i, b in enumerate(bands)]
    heapq.heapify(heap)
    for _ in range(min(workers, sum(b[2] for b in bands)) - len(bands)):
        _, i = heapq.heappop(heap)
        b = bands[i]
        b[3] += 1
        heapq.heappush(heap, (-b[2]/b[3], i))
    for rank in range(max(b[3] for b in bands)):
        for col, skip, count, parts in bands:
            if rank < parts:
                yield col, skip, rank*count//parts, (rank+1)*count//parts


def continuation_query(rows, offset, key_rows):
    """Per-worker query height for a P150a global continuation.

    Keep at least four tasks per head where possible. Smaller tails need
    shorter blocks to keep the 110 workers busy. Never change the key
    reduction width or the boundary between two prompt calls.
    """
    if not 0 < offset < 262144 or offset % 4096:
        return 0
    if offset < 32768 and key_rows == 64:
        return {128: 64, 1024: 256, 2048: 512, 4096: 256}.get(rows, 0)
    if offset >= 32768 and key_rows == 128:
        return {256: 128, 512: 128, 1024: 256, 4096: 512}.get(rows, 0)
    return 0


def sliding_band_heads(rows, heads, window):
    """Heads per SRAM band on the measured P150 buckets, zero to keep the full DRAM band.

    A head uses one 1,152-entry BF16 distance row per query. Limit the live
    band to 24,576 rows in total. All partitions divide the head count so
    global query indices map to local mask planes by a fixed remainder.
    """
    if heads != 24 or window != 1024:
        return 0
    return {512: 24, 1024: 24, 1536: 12, 2048: 12, 3072: 8, 4096: 6, 8192: 3}.get(rows, 0)


def split_projection(rows, local):
    """On the P150, two half-tile writes are costly for a large DRAM band."""
    return rows in (512, 1024, 1536, 2048) or (local and rows in (3072, 4096, 8192))


def local_sliding_range(total, width):
    """A fixed 8K bucket also feeds two contiguous 4K chunks to SDPA."""
    return total == width or (total in (4224, 8192) and width == 4096)


def local_kv_chunk(rows, history, geometry, grid, block):
    """Keep the temporary sink + history + live K/V in distributed SRAM.

    The maximum is two 5,248 by 1,024 BF16 matrices, at most 192 KiB per
    worker on this grid. Private cache storage does not move.
    """
    return (rows in (1024, 1536, 2048, 3072, 4096) and
            0 <= history <= 1024 and history % 128 == 0 and
            geometry == (24, 8, 128, 1024) and grid == (11, 10) and
            block == (256, 128))


def parent_tiles(start, width, total):
    """Origin and extra inter-head stride in units of a 32-row tile."""
    if start < 0 or width <= 0 or total <= width or start + width > total:
        raise ValueError("Invalid attention view extent")
    if start % 32 or width % 32 or total % 32:
        raise ValueError("Expected whole 32-row attention tiles")
    return start // 32, (total - width) // 32


def bind_parent(desc, writer_path, start, width, total):
    """Retain the local SDPA shape, shift only the Q and result page indices."""
    from pathlib import Path

    origin, gap = parent_tiles(start, width, total)
    kernels = list(desc.kernels)
    reader, = [k for k in kernels if Path(k.kernel_source).name == "reader.cpp"]
    writer, = [k for k in kernels if Path(k.kernel_source).name == "writer_interleaved.cpp"]
    writer.kernel_source = str(writer_path)
    for k in (reader, writer):
        k.defines = [*k.defines, ("INK_PARENT_GAP", str(gap)),
                     ("INK_PARENT_ARG", str(len(k.common_runtime_args)))]
        k.common_runtime_args = [*k.common_runtime_args, origin]
    desc.kernels = kernels
