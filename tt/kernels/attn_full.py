# SPDX-License-Identifier: MIT
"""The full attention of several decode rows of a full-attention visit as ONE device program: scores with the
learned relative bias over the last E keys, the future mask, softmax with the per-head sink, the values, and the
output gate. Original to this repository, derived from our sliding form (tt/kernels/attn_row.py).

    z[h, t] = q_h . k_t  +  (bias(h, pos - t) / scale  if pos - t < E, else 0)  +  (MASK if t > pos, else 0)
    p       = softmax over {scale * z[h, t] : t <= pos} and the sink logit scale * sink_z[h] (a key with value zero)
    out_h   = sum_t p[h, t] v_t                                                  (float32)
    gated_h = bf16( out_h * sigmoid(gate_pre_h) )                                (round to nearest even)

This is what a full-attention visit of the decode step computes with three programs per row: the relative mask
program (tt/kernels/relbias.py: bias/scale on the last E keys, 0 beyond, the future masked), the position-bounded
SDPA (modified upstream) and the gate program. Here one program takes every row of a grouped step: several
requests, or the rows of one MTP verification (each row its own position; the cache rows of all of them written
before).

Inputs per row, as the decode step has them:
    q        [1,1,24,128] bf16 tiles, one head per row (the head program's output, with the position's log scale)
    rel      [1,1,24,16] float32 tiles: the clipped relative heads R (with the log scale)
    table    [1,1,16,E] float32 tiles: the relative table with reversed columns, times 1/scale (attn_row.table_tensor),
             or its 32 column shifts (attn_row.shifted_table_tensor: each window read as one tile, no shift products;
             the same values, see attn_row.py)
    k, v     the full-attention caches [pages, 8, 64, 128] (bf16, bfp8 or bfp4 tiles), this token's row written
    pos      int32 [1,1]: the position; pages int32 [1, entries]: the row's page table
    sink     [24,1] bf16 tiles: sink / scale (z units), written by the head program this step
    bundle   the float32 Q bundle row; the gate's pre-activation from tile `gate_offset`
Output: the gated rows [1,1,R,3072] bf16 tiles, row r of row r (what the output projection reads).

Work per row uses 8 KV heads x S workers (S up to 6, chosen by row count). A head has P softmax partials.
P defaults to S. INKLING_ATTN_FULL_PARTS=6 fixes P across batch sizes, keeping the same program geometry.
Worker (g, s) accumulates partials [P s / S, P (s+1) / S) in order. Partial j covers key tiles [n j / P,
n (j+1) / P), where n = pos / 32 + 1. Each chunk of up to MAX_TILES contributes to a running maximum, sum and
output. A chunk whose keys all lie E or more positions back skips the table window (its bias is zero). Worker
(g, 0) combines the P partials with the sink, normalizes, applies the gate and writes the three heads' 384
values of its row (attn_row's writer).

With paired=True the caller guarantees adjacent queries address the same
32-key tile. The launcher checks buffer sharing within each pair. One group
of workers now computes both sets of heads, with separate causal masks.

All softmax arithmetic is float32 on the SFPU, on the Dest rows 0..3 only.
"""
import os
from pathlib import Path

from . import attn_row

_KDIR = Path(__file__).with_suffix("")
_WRITER = Path(__file__).with_name("attn_row") / "write.cpp"
(CB_Q, CB_R, CB_K, CB_V, CB_T, CB_SH, CB_WIN, CB_MASK, CB_E0, CB_P, CB_O, CB_ML, CB_RECV, CB_SINK, CB_GATE, CB_OUT,
 CB_INFO, CB_SCRATCH, CB_WINFO, CB_ORUN, CB_MLRUN) = range(21)
EXTENT = attn_row.EXTENT          # the relative table's extent
MAX_TILES = attn_row.MAX_TILES    # key tiles per chunk
SPLITS = (6, 5, 4, 3, 2, 1)       # physical workers per KV head
MASK = attn_row.MASK
SCRATCH_PAGES = 64 + 4 * 2048 + 4096 + 2048     # read.cpp: position, q tiles, rel tile, sink tile


def tile_bytes(dtype):
    import ttnn
    sizes = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}
    return sizes.get(dtype)


def splits(rows, workers):
    """Workers per KV head for this many rows on `workers` cores, or None. INKLING_ATTN_FULL_SPLITS fixes it (1 to
    6); otherwise the most, up to 6, for which every row gets its 8 S workers."""
    forced = os.getenv("INKLING_ATTN_FULL_SPLITS")
    if forced:
        s = int(forced)
        if s not in SPLITS:
            raise ValueError(f"INKLING_ATTN_FULL_SPLITS takes one of {SPLITS}")
        return s if 8 * s * rows <= workers else None
    for s in SPLITS:
        if 8 * s * rows <= workers:
            return s
    return None


def reduction_parts(workers):
    """Number of logical softmax partials for a KV group, independent of the row schedule when fixed."""
    setting = os.getenv("INKLING_ATTN_FULL_PARTS") or "0"
    if setting not in ("0", "6"):
        raise ValueError("INKLING_ATTN_FULL_PARTS must be 0 (worker count) or 6")
    return workers if setting == "0" else 6


def fits(q, rel, table, k_cache, v_cache, position, pages, sink, bundle, gate_offset):
    import ttnn
    interleaved = lambda t: t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED  # noqa: E731
    return (tuple(q.shape) == (1, 1, 24, 128) and q.dtype == ttnn.bfloat16 and q.layout == ttnn.TILE_LAYOUT
            and tuple(rel.shape) == (1, 1, 24, 16) and rel.dtype == ttnn.float32 and interleaved(rel)
            and attn_row.table_fits(table, EXTENT)
            and len(k_cache.shape) == 4 and tuple(k_cache.shape)[1:] == (8, 64, 128)
            and tuple(v_cache.shape) == tuple(k_cache.shape)
            and tile_bytes(k_cache.dtype) is not None and tile_bytes(v_cache.dtype) is not None
            and k_cache.layout == v_cache.layout == ttnn.TILE_LAYOUT and interleaved(k_cache) and interleaved(v_cache)
            and tuple(position.shape) == (1, 1) and position.dtype == ttnn.int32
            and len(pages.shape) == 2 and pages.shape[0] == 1 and pages.dtype == ttnn.int32
            # The reader allocates per-worker map scratch from the actual
            # entry count. One million positions need 16,384 pages.
            # VerifyPages adds an aligned line for the final padded anchor.
            and 1 <= pages.shape[1] <= 16384 + 16 and pages.layout == ttnn.ROW_MAJOR_LAYOUT
            and tuple(sink.shape) == (24, 1) and sink.dtype == ttnn.bfloat16 and interleaved(sink)
            and bundle.dtype == ttnn.float32 and interleaved(bundle)
            and 32 * gate_offset + 24 * 128 <= bundle.shape[-1])


def _same_layouts(rows):
    first = [attn_row._accessor(t) for t in rows[0]]
    return all([attn_row._accessor(t) for t in row] == first and row[3].dtype == rows[0][3].dtype
               and row[4].dtype == rows[0][4].dtype and row[6].shape[1] == rows[0][6].shape[1]
               and attn_row.is_shifted(row[2], EXTENT) == attn_row.is_shifted(rows[0][2], EXTENT) for row in rows[1:])


def fits_chunks(rows, gate_offset):
    """Whether attend_chunks takes these rows: each fits, all have the same tensor layouts and data formats (one
    set of compile-time arguments), at most 32 rows (the rows of the output tiles), 8 workers a row."""
    if not 1 <= len(rows) <= 32 or not all(fits(*row, gate_offset) for row in rows) or not _same_layouts(rows):
        return False
    _, workers = attn_row._workers(rows[0][0].device())
    return splits(1, workers) is not None


def chunks_of(count, workers):
    """(first, end) of the consecutive groups of rows that one program each takes, when `count` rows need more
    than `workers` cores in one: each group as many of the remaining rows as fit (8 workers a row at least)."""
    groups, first = [], 0
    while first < count:
        size = count - first
        while size > 1 and splits(size, workers) is None:
            size -= 1
        if splits(size, workers) is None:
            raise ValueError(f"attn_full: a row needs 8 workers, the device has {workers}")
        groups.append((first, first + size))
        first += size
    return groups


def attend_chunks(rows, gate_offset, scale, out=None):
    """attend_many of R rows as one program if their workers fit the device, else as consecutive groups
    (chunks_of), one program each, into the rows of one output [1,1,R,3072]."""
    import ttnn

    if len(rows) > 1 and os.getenv("INKLING_ATTN_WAVES") == "joined":
        from . import attn_waves, attn_full as kernel
        if out is None:
            out = attn_waves.allocate(rows)
        return attn_waves.execute(kernel, rows, gate_offset, scale, out)
    groups = chunks_of(len(rows), attn_row._workers(rows[0][0].device())[1])
    if len(groups) == 1:
        return attend_many(rows, gate_offset, scale, out=out)
    if out is None:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, len(rows), 24 * 128)), ttnn.bfloat16,
                                             ttnn.TILE_LAYOUT, rows[0][0].device(), ttnn.DRAM_MEMORY_CONFIG)
    for first, end in groups:
        attend_many(rows[first:end], gate_offset, scale, out=out, first_row=first)
    return out


def assignments(traffic, rows, splits, columns):
    """Map logical (row, head, stripe) to a physical worker and its reader NoC.

    NoC 0 reads from the right half of the active grid. Alternate the KV
    heads between the halves to keep the same head together across rows.
    The 'split' control leaves the original row-major order in place.
    """
    count = 8 * rows * splits
    if traffic == "split":
        left = set(sorted(range(count), key=lambda i: i % columns)[:count//2])
        return [(i, int(i in left)) for i in range(count)]
    if traffic != "right":
        raise ValueError("INKLING_FULL_NETWORK expects base, right or split")
    ordered = sorted(range(count), key=lambda i: -(i % columns))
    halves = (iter(sorted(ordered[:count//2])), iter(sorted(ordered[count//2:])))
    plan = []
    for head in range(8 * rows):
        lane = head % 2
        plan.extend((next(halves[lane]), lane) for _ in range(splits))
    return plan


def exchange_group(owners, enabled):
    """Give consecutive rows of one sequence a shared read on the same KV head.

    Owners include the page-map address. Alias checks are all-or-nothing
    within each group. Unrelated slots keep their existing pair schedule.
    """
    count = len(owners)
    if not enabled or count not in (3, 4, 8):
        return 0
    width = min(count, 4)
    if any(owners[r] != owners[r-r%width] for r in range(count)):
        return 0
    return width


def attend_many(rows, gate_offset, scale, out=None, first_row=0, *, second=None, partitions=None,
                paired=False):
    """The gated rows [1,1,R,3072] bf16 of R rows (each: q, rel, table, k cache, v cache, position, pages, sink,
    bundle), row r of row r; allocated unless `out` is given. first_row: row r writes row first_row + r of `out`."""
    import ttnn

    total = len(rows)
    if paired:
        # One worker group per pair. Its single stream of K/V tiles can
        # serve two queries only with the same cache, page map and table.
        # At width three, reuse the last input in the unused fourth lane.
        # Its writer never emits a fourth output.
        if total not in (3, 4, 8, 16) or not _same_layouts(rows):
            raise ValueError("Full attention requires compatible rows at width 3, 4, 8 or 16")
        if any(a[i].buffer_address() != b[i].buffer_address()
               for a, b in zip(rows[::2], rows[1::2]) for i in (2, 3, 4, 6)):
            raise ValueError("Paired full attention needs identical tables, maps and K/V buffers")
        others = [rows[min(i + 1, total - 1)] for i in range(0, total, 2)]
        rows = rows[::2]
    R = len(rows)
    device = rows[0][0].device()
    grid, budget = attn_row._workers(device)
    S = splits(R, budget) if partitions is None else partitions
    if S not in SPLITS or 8 * R * S > budget:
        raise ValueError(f"attn_full: {R} rows need {8 * R} workers at least")
    consts = attn_row.constants(device)
    if out is None:
        if first_row:
            raise ValueError("attn_full: rows past the first need the output they belong to")
        out = ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, total, 24 * 128)), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                             device, ttnn.DRAM_MEMORY_CONFIG)
    from .attn_waves import destinations
    targets = destinations(out, second, first_row, total)
    per_row = 8 * S
    from .worker_grid import decode_workers
    coords, cores = decode_workers(grid.x, per_row * R)
    traffic = os.getenv("INKLING_FULL_NETWORK") or "base"
    if traffic != "base":
        mapping = assignments(traffic, R, S, grid.x)
        coords = [coords[i] for i, _ in mapping]
    places = [device.worker_core_from_logical_core(c) for c in coords]

    k_cache, v_cache, pages = rows[0][3], rows[0][4], rows[0][6]
    k_bytes, v_bytes = tile_bytes(k_cache.dtype), tile_bytes(v_cache.dtype)
    entries = int(pages.shape[1])
    inputs = [(q, rel, table, k, v, position, page_table, consts, sink, bundle)
              for q, rel, table, k, v, position, page_table, sink, bundle in rows]
    reader_ct = [S, EXTENT, 64, entries, MAX_TILES, gate_offset, k_bytes, v_bytes]
    for t in inputs[0]:
        reader_ct += attn_row._accessor(t)
    # Two queries can use the same cache, including its page IDs. Choose peers
    # using addresses. Equal layouts alone would mix independent requests.
    threshold = int(os.getenv("INKLING_ATTN_FULL_EXCHANGE") or 0)
    if threshold < 0:
        raise ValueError("INKLING_ATTN_FULL_EXCHANGE takes the starting context length or 0")
    fan = 0
    mates = [None] * R
    if threshold:
        shared = [tuple(row[i].buffer_address() for i in (3, 4, 6)) for row in inputs]
        fan = exchange_group(shared, os.getenv("INKLING_FULL_FAN") == "1")
        for r in range(0, R - 1, 2):
            if shared[r] == shared[r+1]:
                mates[r], mates[r+1] = r+1, r
    exchange = any(m is not None for m in mates)
    reader_rt, writer_rt, compute_rt = [], [], []
    for r, row in enumerate(inputs):
        addresses = [t.buffer_address() for t in row]
        address, offset = targets[r * (2 if paired else 1)]
        for local in range(per_row):
            i = r * per_row + local
            g, s = divmod(local, S)
            lead = places[r * per_row + g * S]
            args = [g, s, *addresses]
            if fan:
                args.append(r % fan)
                start = r - r % fan
                for m in range(start, start+fan):
                    peer = places[m * per_row + local]
                    args += [peer.x, peer.y, inputs[m][5].buffer_address()]
            elif exchange:
                m = mates[r]
                if m is None:
                    args += [0] * 4
                else:
                    peer = places[m * per_row + local]
                    args += [1 + (r & 1), peer.x, peer.y, inputs[m][5].buffer_address()]
            writer = [s, lead.x, lead.y, address, g, offset]
            if paired:
                # Arguments 12..24 can hold four peer descriptions.
                if len(args) > 26:
                    raise ValueError("Too many attention exchange peers")
                args += [0] * (26 - len(args))
                args.extend(others[r][j].buffer_address() for j in (0, 1, 5, 7, 8))
                mate = 2 * r + 1
                writer.extend([int(mate < total), *targets[min(mate, total - 1)]])
            reader_rt.append((coords[i], args))
            writer_rt.append((coords[i], writer))
            compute_rt.append((coords[i], [s]))
    parts = reduction_parts(S)
    writer_ct = [parts] + attn_row._accessor(out)
    compute_ct = [EXTENT, attn_row.f32_bits(scale), MAX_TILES]

    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = getattr(ttnn.MathFidelity, os.getenv("INKLING_ATTN_FULL_FIDELITY", "HiFi3"))
    cfg.fp32_dest_acc_en = True
    cfg.dst_full_sync_en = True
    cfg.math_approx_mode = False
    from .rownorm import _vector_unpack_mode
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for cb in (CB_RECV, CB_SINK, CB_GATE, CB_ORUN, CB_MLRUN):    # copied into Dest as float32
        modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)

    def cb(index, tiles, dtype, page):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)
        return ttnn.CBDescriptor(total_size=tiles * page, core_ranges=cores, format_descriptors=[fmt])

    F32, BF16 = 4096, 2048
    ahead = 2                                                     # the next chunk's operands arrive meanwhile
    scratch = SCRATCH_PAGES + (entries * 4 + 127) // 64 * 64
    if fan:
        scratch += (fan-1)*64
    # The shifted table: the reader fills CB_WIN (as far ahead as the keys); CB_T and CB_SH stay unused.
    shifted = attn_row.is_shifted(rows[0][2], EXTENT)
    if any(attn_row.is_shifted(row[2], EXTENT) != shifted for row in rows):
        raise ValueError("attn_full: the rows of one program take one form of the table")
    win_pages = MAX_TILES * ahead if shifted else MAX_TILES
    defines = [("ATTN_TABLE_SHIFTS", str(win_pages))] if shifted else []
    writer_flags = []
    if paired:
        if not shifted or parts != 6:
            raise ValueError("Paired attention requires six softmax partials and the shifted table")
        # A second position, Q, relative row and sink follow the map
        # and the exchange scratch space (up to four 64-byte peer slots).
        scratch += SCRATCH_PAGES + 256
        defines.append(("ATTN_TWO_ROWS", str(parts)))
        writer_flags = [("ATTN_TWO_ROWS", str(parts)), ("ATTN_FULL_PAIR", "1")]
    if parts != S:
        defines.append(("ATTN_FIXED_PARTS", str(parts)))
    buffers = [cb(CB_Q, 4, ttnn.bfloat16, BF16), cb(CB_R, 1, ttnn.float32, F32),
               cb(CB_K, 4 * MAX_TILES * ahead, k_cache.dtype, k_bytes),
               cb(CB_V, 4 * MAX_TILES * ahead, v_cache.dtype, v_bytes),
               cb(CB_T, 1 if shifted else (MAX_TILES + 1) * ahead, ttnn.float32, F32),
               cb(CB_SH, 1 if shifted else 2, ttnn.float32, F32),
               cb(CB_WIN, win_pages, ttnn.float32, F32), cb(CB_MASK, 2, ttnn.float32, F32),
               cb(CB_E0, 1, ttnn.float32, F32), cb(CB_P, MAX_TILES, ttnn.bfloat16, BF16),
               cb(CB_O, 4, ttnn.float32, F32), cb(CB_ML, 1, ttnn.float32, F32),
               cb(CB_RECV, 5 * parts, ttnn.float32, F32), cb(CB_SINK, 1, ttnn.float32, F32),
               cb(CB_GATE, 4, ttnn.float32, F32), cb(CB_OUT, 4, ttnn.bfloat16, BF16),
               cb(CB_INFO, 1, ttnn.uint32, 64), cb(CB_SCRATCH, 1, ttnn.uint32, scratch),
               cb(CB_WINFO, 1, ttnn.uint32, 64), cb(CB_ORUN, 4, ttnn.float32, F32),
               cb(CB_MLRUN, 1, ttnn.float32, F32)]
    kernel = lambda source, ct, rt, config, defines=(): ttnn.KernelDescriptor(  # noqa: E731
        kernel_source=str(source), core_ranges=cores, compile_time_args=ct, runtime_args=rt, defines=list(defines),
        config=config)
    reader_defines = defines + ([("ATTN_EXCHANGE_AT", str(threshold))] if exchange else [])
    if fan:
        reader_defines.append(("ATTN_READ_FAN", str(fan)))
    kernels = [kernel(_KDIR / "compute.cpp", compute_ct, compute_rt, cfg, defines)]
    if traffic == "base":
        kernels += [kernel(_KDIR / "read.cpp", reader_ct, reader_rt, ttnn.ReaderConfigDescriptor(), reader_defines),
                    kernel(_WRITER, writer_ct, writer_rt, ttnn.WriterConfigDescriptor(), writer_flags)]
    else:
        from .worker_grid import routed_worker_ranges
        # Keep ownership of rows, partitions and reductions unchanged.
        # Only data movement uses the second network on selected workers.
        nocs = [ttnn.NOC.NOC_0, ttnn.NOC.NOC_1]
        for side in (0, 1):
            indices = [i for i, (_, owner) in enumerate(mapping) if owner == side]
            if not indices:
                continue
            chosen = routed_worker_ranges([coords[i] for i in indices], True)
            for path, ct, rt, cpu, noc, flags in (
                    (_KDIR / "read.cpp", reader_ct, reader_rt, ttnn.DataMovementProcessor.RISCV_1,
                     nocs[side], reader_defines),
                    (_WRITER, writer_ct, writer_rt, ttnn.DataMovementProcessor.RISCV_0, nocs[1-side], writer_flags)):
                dm = ttnn.DataMovementConfigDescriptor(processor=cpu, noc=noc)
                kernels.append(ttnn.KernelDescriptor(
                    kernel_source=str(path), core_ranges=chosen, compile_time_args=ct,
                    runtime_args=[rt[i] for i in indices], defines=flags, config=dm))
    semaphores = [ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, cores, 0)]
    if exchange:
        semaphores.extend(ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in (1, 2))
    tensors = [t for row in inputs for t in row]
    if paired:
        tensors.extend(t for row in others for t in row)
    outputs = [out] if second is None else [out, second]
    ttnn.generic_op([*tensors, *outputs], ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers, semaphores=semaphores))
    return out


def reference(q, rel, table_t, k_cache, v_cache, pos, pages, sink_z, gate_pre, scale):
    """float64 host reference with the program's definition. q [24,128], rel [24,16], table_t [16,E] (as
    attn_row.table_host, i.e. already /scale), caches [P,8,64,128], pos, pages list, sink_z [24] (z units), gate_pre
    [3072]. Returns the gated row [3072] before the bf16 rounding."""
    import torch
    E = table_t.shape[-1]
    t = torch.arange(0, pos + 1)
    keys = torch.stack([k_cache[pages[int(x) // 64], :, int(x) % 64] for x in t]).double()      # [n, 8, 128]
    vals = torch.stack([v_cache[pages[int(x) // 64], :, int(x) % 64] for x in t]).double()
    cols = (E - 1 - pos + t).long()                                                              # table columns
    near = cols >= 0
    out = torch.zeros(24, 128, dtype=torch.float64)
    for h in range(24):
        g = h // 3
        bias = torch.zeros(len(t), dtype=torch.float64)
        bias[near] = rel[h].double() @ table_t[:, cols[near]].double()
        z = keys[:, g] @ q[h].double() + bias
        logits = torch.cat([scale * z, torch.tensor([scale * float(sink_z[h])], dtype=torch.float64)])
        p = torch.softmax(logits, 0)[:-1]
        out[h] = p @ vals[:, g]
    gate = torch.sigmoid(gate_pre.double().reshape(24, 128))
    return (out * gate).reshape(-1)
