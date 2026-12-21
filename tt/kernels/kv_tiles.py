# SPDX-License-Identifier: MIT
"""The K and V rows of several decode rows into their paged caches as ONE device program, as paged_update_cache
writes one row into one cache per program. Original to this repository.

A full-attention visit of the grouped step wrote every row's K and V row with two paged_update_cache programs
(decode60 round 21: 256 programs and 2.1 ms of a 16-request step). Here:

    for every cache (the K or V cache of a group of rows: one request, or the rows of one sequence), KV head g,
    dim tile i and cache tile the group's rows land in:
        the tile as stored (bf16, bfp8 or bfp4) -> Dest, exact
        row pos % 32 of each of those rows <- head g's 32 values of dim tile i of that row's K or V row (bf16)
        Dest -> the cache's format -> the tile's place

Untouched rows keep their values: a block-float face row is unpacked exactly and packs to the same shared exponent
and mantissas. The new rows are rounded to the cache's format by the packer from their bf16 values, as
paged_update_cache's tilize packs them. Rows of one sequence that share a tile are put in by one worker in one pass
(their positions are device values; the reader groups them).

Inputs: groups [(k_cache, v_cache, [(k_row, v_row, position, page_table), ...]), ...]: caches [pages, 8, 64, 128]
tiles in DRAM (one dtype for all K caches and one for all V caches: bf16, bfp8 or bfp4), rows [1,1,8,128] bf16 tiles
(one head per row), positions int32 [1,1], page tables int32 [1, entries] row-major (each row its own or a shared
one: the rows of a group map the same pages). Up to 8 rows a group.

Workers: per cache a block of w workers (w = min(32, cores // caches)), each with a contiguous range of the 32 items
(KV head, dim tile) of its cache.
"""
import os
from pathlib import Path

_KDIR = Path(__file__).with_suffix("")
(CB_CACHE_K, CB_CACHE_V, CB_STAGE, CB_MASK, CB_OUT_K, CB_OUT_V, CB_INFO, CB_WINFO, CB_ADDR, CB_SCRATCH) = range(10)
MAX_ROWS = 8
ITEMS = 32                         # 8 KV heads x 4 dim tiles a cache


def tile_bytes(dtype):
    import ttnn
    return {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}.get(dtype)


def _accessor(t):
    import ttnn
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def fits(groups):
    import ttnn
    if not groups or not groups[0][2]:
        return False
    k0, v0, rows0 = groups[0]
    p0 = rows0[0][3]
    for k, v, rows in groups:
        if not 1 <= len(rows) <= MAX_ROWS:
            return False
        for cache, like in ((k, k0), (v, v0)):
            if (len(cache.shape) != 4 or tuple(cache.shape)[1:] != (8, 64, 128) or cache.dtype != like.dtype
                    or tile_bytes(cache.dtype) is None or cache.layout != ttnn.TILE_LAYOUT
                    or cache.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                    or _accessor(cache) != _accessor(like)):
                return False
        for k_row, v_row, position, pages in rows:
            if (len(pages.shape) != 2 or pages.shape[0] != 1 or pages.dtype != ttnn.int32
                    or pages.layout != ttnn.ROW_MAJOR_LAYOUT or pages.shape[1] != p0.shape[1]
                    or _accessor(pages) != _accessor(p0)):
                return False
            for kind, row in enumerate((k_row, v_row)):
                # Paired sliding projections land on disjoint L1 shards.
                if (tuple(row.shape) != (1, 1, 8, 128) or row.dtype != ttnn.bfloat16 or row.layout != ttnn.TILE_LAYOUT
                        or _accessor(row) != _accessor(rows0[0][kind])):
                    return False
            if (tuple(position.shape) != (1, 1) or position.dtype != ttnn.int32
                    or _accessor(position) != _accessor(rows0[0][2])):
                return False
    return True


def write(groups):
    """Every row's K and V row into its group's caches at its position, one program."""
    import ttnn

    if not fits(groups):
        raise ValueError("kv_tiles: the caches, page tables, rows or positions do not fit")
    if os.getenv("INKLING_KV_STRIPS") == "1":
        from .pack_kv import launch

        if launch(groups):
            return
    k0, v0, rows0 = groups[0]
    p0 = rows0[0][3]
    device = k0.device()
    grid = device.compute_with_storage_grid_size()
    caches = 2 * len(groups)
    per_cache = min(ITEMS, (grid.x * grid.y) // caches)
    if per_cache < 1:
        raise ValueError(f"kv_tiles: {caches} caches need a worker each")
    from .worker_grid import routed_worker_ranges
    count = per_cache * caches
    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(count)]
    cores = routed_worker_ranges(coords, True)
    k_bytes, v_bytes = tile_bytes(k0.dtype), tile_bytes(v0.dtype)
    reader_ct = [64, int(p0.shape[1]), k_bytes, v_bytes] + _accessor(k0) + _accessor(v0) + _accessor(p0) \
        + _accessor(rows0[0][2]) + _accessor(rows0[0][0]) + _accessor(rows0[0][1])
    writer_ct = [k_bytes, v_bytes] + _accessor(k0) + _accessor(v0)
    reader_rt, compute_rt, writer_rt = [], [], []
    worker = 0
    for k_cache, v_cache, rows in groups:
        for kind, cache in enumerate((k_cache, v_cache)):
            row_words = []
            for k_row, v_row, position, pages in rows:
                row_words += [(v_row if kind else k_row).buffer_address(), position.buffer_address(),
                              pages.buffer_address()]
            # TTNN v0.80 hashes the number of workers, but omits the argument count on
            # each worker. A cached two-row reader would truncate the next three-row update.
            # Keep the argument layout fixed even for mixed groups. The reader uses len(rows).
            row_words.extend([0] * (3 * (MAX_ROWS - len(rows))))
            for w in range(per_cache):
                first, end = ITEMS * w // per_cache, ITEMS * (w + 1) // per_cache
                c = coords[worker]
                reader_rt.append((c, [kind, cache.buffer_address(), len(rows), first, end - first, *row_words]))
                compute_rt.append((c, [kind]))
                writer_rt.append((c, [kind, cache.buffer_address()]))
                worker += 1
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.dst_full_sync_en = True
    cfg.math_approx_mode = False

    def cb(index, pages_, dtype, page):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)
        return ttnn.CBDescriptor(total_size=pages_ * page, core_ranges=cores, format_descriptors=[fmt])

    scratch = 2 * MAX_ROWS * 64 + MAX_ROWS * 128
    buffers = [cb(CB_CACHE_K, 2, k0.dtype, k_bytes), cb(CB_CACHE_V, 2, v0.dtype, v_bytes),
               cb(CB_STAGE, 2, ttnn.bfloat16, 2048), cb(CB_MASK, 2, ttnn.bfloat16, 2048),
               cb(CB_OUT_K, 2, k0.dtype, k_bytes), cb(CB_OUT_V, 2, v0.dtype, v_bytes),
               cb(CB_INFO, 1, ttnn.uint32, 64), cb(CB_WINFO, 1, ttnn.uint32, 64), cb(CB_ADDR, 2, ttnn.uint32, 64),
               cb(CB_SCRATCH, 1, ttnn.uint32, scratch)]
    kernel = lambda source, ct, rt, config: ttnn.KernelDescriptor(  # noqa: E731
        kernel_source=str(_KDIR / source), core_ranges=cores, compile_time_args=ct, runtime_args=rt, defines=[],
        config=config)
    kernels = [kernel("read.cpp", reader_ct, reader_rt, ttnn.ReaderConfigDescriptor()),
               kernel("write.cpp", writer_ct, writer_rt, ttnn.WriterConfigDescriptor()),
               kernel("compute.cpp", [], compute_rt, cfg)]
    tensors = []
    for k_cache, v_cache, rows in groups:
        tensors += [k_cache, v_cache]
        for row in rows:
            tensors += list(row)
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers))
