# SPDX-License-Identifier: MIT
"""The sliding attention of one decode row as ONE device program: scores with the learned relative bias and the
window mask, softmax with the per-head sink, the values, and the output gate. Original to this repository.

Replaces, per sliding visit (after the head program and, with INKLING_HEADROWS_CACHE_WRITE, the cache rows): the
relative mask program (13.6 us at position 470), the position-bounded SDPA (34.9 us, modified upstream) and the
gate program (4.4 us).

    z[h, t] = q_h . k_t  +  bias(h, pos - t) / scale  +  (0, or MASK when t is outside [pos - E + 1, pos])
    p       = softmax over {scale * z[h, t]} and the sink logit scale * sink_z[h] (a key with value zero)
    out_h   = sum_t p[h, t] v_t                                                  (float32)
    gated_h = bf16( out_h * sigmoid(gate_pre_h) )                                (round to nearest even)

Inputs, as the decode step has them:
    q        [1,1,24,128] bf16 tiles, one head per row (the head program's output; may be L1-sharded)
    rel      [1,1,24,16] float32 tiles: the clipped relative heads R
    table    [1,1,16,E] float32 tiles: the relative table with reversed columns, T[k, c] = P[k, E-1-c], times
             1/scale (table_tensor)
    k, v     the sliding ring caches [pages, 8, 64, 128] bf16 or bfp8, this token's row already written
    pos      int32 [1,1]: the local position in the ring's chronological view; pages int32 [1, pages]
    sink     [24,1] bf16 tiles: sink / scale (z units), written by the head program this step
    bundle   the float32 Q bundle row; the gate's pre-activation from tile `gate_offset`
Output: the gated row [1,1,1,3072] bf16 tiles, row 0 (what the output projection reads).

Work: per request 8 KV heads x S workers (S from SPLITS, by the number of requests; 5 for one). Worker (g, s) takes
a contiguous run of the live 32-key tiles of head g (tt/kernels/attn_row/split.hpp) and works through it in chunks
of at most MAX_TILES. For every chunk it computes the scores of the three query heads of g in Dest rows 0..2 (the
reader copies those heads' rows of q and R into rows 0..2 of its own tiles) and sends worker (g, 0) a partial
result: the running maximum m, the sum of exp(scale (z - m)) and the unnormalized output rows. Worker (g, 0)
combines the partials of its head (at most MAX_PARTIALS) with the sink, normalizes, applies the gate and writes the
three heads' 384 values of its request's row of the output. Several requests are one program: request r owns
workers 8 S r .. 8 S (r+1) - 1 and row r of the output.

All softmax arithmetic is float32 on the SFPU, on the Dest rows 0..3 only (4 of 32 SFPU vectors per tile).

The table may instead be the 32 column shifts of the reversed table (shifted_table_tensor; decode60 round 23,
INKLING_ATTN_TABLE_SHIFTS=1, read per call, layer_table): the program then reads each key tile's window as one tile,
rows 0..15 only (2 KB in place of 4.6 KB of table a key tile), and the compute kernel skips the two shift products
per key tile. The windows have the same values: a shift product multiplies each table value by one 1.0 and adds
zeros (exact in float32 at HiFi3, which takes every product bit of a 1.0 operand), and the score product converts
its operands the same way either way. The program takes the form from the table's shape.
"""
import os
import struct
from pathlib import Path

_KDIR = Path(__file__).with_suffix("")
(CB_Q, CB_R, CB_K, CB_V, CB_T, CB_SH, CB_WIN, CB_MASK, CB_E0, CB_P, CB_O, CB_ML, CB_RECV, CB_SINK, CB_GATE, CB_OUT,
 CB_INFO, CB_SCRATCH, CB_WINFO) = range(19)
EXTENT = 1024                     # the sliding window
MAX_TILES = 7                     # key tiles per chunk: Dest holds 7 score tiles and the statistics tile
MAX_PARTIALS = 6                  # partials per head: Dest holds their statistics tiles and the sink (compute.cpp)
SPLITS = (1, 2, 3, 5, 6)          # workers per KV head with at most MAX_PARTIALS partials at every position
MASK = -16384.0                   # z of a hidden key (the SDPA's decode mask value)
SH, BELOW, ABOVE, E0, ZERO = 0, 64, 96, 128, 129
CONST_TILES = 130


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def constants_host():
    """[1, 1, 32, 130 * 32] float32: tile 2*sh+h the shift tile half h for a shift sh (window[k, c] = concatenated
    table column sh + c), tile 64+k the mask row hiding columns c < k, tile 96+k the mask row hiding c > k (row 0;
    k = 0 and k = 31 hide nothing), tile 128 a column of ones (column 0 of every row), tile 129 zeros."""
    import torch
    tiles = torch.zeros(CONST_TILES, 32, 32)
    for sh in range(32):
        for c in range(32):
            r = sh + c
            tiles[2 * sh + (r >= 32), r % 32, c] = 1.0
    for k in range(32):
        tiles[BELOW + k, 0, :k] = MASK
        tiles[ABOVE + k, 0, k + 1:] = MASK
    tiles[E0, :, 0] = 1.0
    return tiles.permute(1, 0, 2).reshape(1, 1, 32, CONST_TILES * 32).contiguous()


_CONSTANTS = {}
_CONFIG_RECORD = set()
_RECT_CACHE = {}


def constants(device):
    import ttnn
    key = id(device)
    if key not in _CONSTANTS:
        _CONSTANTS[key] = (device, ttnn.from_torch(constants_host(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                                   device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG))
    return _CONSTANTS[key][1]


def table_host(proj, scale):
    """proj [16, E] (P). T[k, c] = P[k, E-1-c] / scale, float32 [1, 1, 16, E]."""
    import torch
    p = proj.detach().float()
    assert p.dim() == 2 and p.shape[0] == 16 and p.shape[1] % 32 == 0
    return (torch.flip(p, dims=[1]) * torch.tensor(1.0 / scale, dtype=torch.float32)).reshape(1, 1, 16, -1).contiguous()


def table_tensor(device, proj, scale):
    import ttnn
    return ttnn.from_torch(table_host(proj, scale), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def table_shifts():
    """INKLING_ATTN_TABLE_SHIFTS=1 (read per call): the attention programs take the tables' column shifts."""
    return os.getenv("INKLING_ATTN_TABLE_SHIFTS") == "1"


def layer_table(weights):
    """The table an attention program of this layer takes now: the column shifts with INKLING_ATTN_TABLE_SHIFTS=1
    (when the weights hold them), else the reversed table; None without either."""
    shifts = getattr(weights, "attn_row_shifts", None)
    return shifts if shifts is not None and table_shifts() else getattr(weights, "attn_row_table", None)


def shifted_table_host(proj, scale):
    """[1, 1, 32*32, (E/32 + 1)*32] float32: shift sigma of the reversed table T (table_host) in tile row sigma, its
    rows 0..15 (rows 16..31 zero); tile column u holds the columns 32(u-1)+sigma .. 32(u-1)+sigma+31 of T, zero
    outside 0..E-1. The window of key tile j at position pos (columns E-1-pos+32j .. +31 of T) is tile a+1 of shift
    sigma, where E-1-pos+32j = 32a + sigma."""
    import torch
    t = table_host(proj, scale).reshape(16, -1)
    E = t.shape[1]
    tiles = E // 32 + 1
    padded = torch.zeros(16, E + 64, dtype=torch.float32)        # columns -32 .. E+31 of T
    padded[:, 32:32 + E] = t
    out = torch.zeros(32, 32, tiles * 32, dtype=torch.float32)
    for sigma in range(32):
        out[sigma, :16] = padded[:, sigma:sigma + tiles * 32]
    return out.reshape(1, 1, 32 * 32, tiles * 32).contiguous()


def shifted_table_tensor(device, proj, scale):
    import ttnn
    return ttnn.from_torch(shifted_table_host(proj, scale), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                           device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def is_shifted(table, extent=EXTENT):
    """Whether `table` is shifted_table_tensor's form (else table_tensor's)."""
    return tuple(table.shape) == (1, 1, 32 * 32, (extent // 32 + 1) * 32)


def table_fits(table, extent=EXTENT):
    import ttnn
    plain = len(table.shape) == 4 and tuple(table.shape)[:3] == (1, 1, 16) and table.shape[-1] == extent
    return (plain or is_shifted(table, extent)) and table.dtype == ttnn.float32 and table.layout == ttnn.TILE_LAYOUT


def window(pos, extent=EXTENT):
    """(j0, n): the first live key tile and the number of live key tiles at local position pos (split.hpp)."""
    lo = max(0, pos - extent + 1)
    return lo // 32, pos // 32 - lo // 32 + 1


def count_of(n, s, splits):
    return n * (s + 1) // splits - n * s // splits


def chunks(count):
    return 1 if count == 0 else -(-count // MAX_TILES)


def partials(n, splits):
    return sum(chunks(count_of(n, x, splits)) for x in range(splits))


def most_partials(splits, extent=EXTENT):
    """The receive slots worker (g, 0) needs: the most partials of a head at any position."""
    return max(partials(n, splits) for n in range(1, extent // 32 + 2))


def splits(requests, workers):
    """Workers per KV head for this many requests on `workers` cores, or None. INKLING_ATTN_ROW_SPLITS fixes it (one
    of SPLITS); otherwise the largest of 5, 3, 2, 1 for which every request gets its 8 S workers."""
    forced = os.getenv("INKLING_ATTN_ROW_SPLITS")
    if forced:
        s = int(forced)
        if s not in SPLITS:
            raise ValueError(f"INKLING_ATTN_ROW_SPLITS takes one of {SPLITS}")
        return s if 8 * s * requests <= workers else None
    for s in (5, 3, 2, 1):
        if 8 * s * requests <= workers:
            return s
    return None


def panel_workers(rows, budget, original, paired, limit):
    """Spread the one-worker arithmetic over spare workers for narrow blocks."""
    if limit not in (0, 1, 2, 3, 4, 5):
        raise ValueError("INKLING_ATTN_ROW_PANELS expects a worker limit between 0 and 5")
    if (paired and rows != 1) or original != 1 or limit < 2:
        return original
    return max(1, min(limit, budget // (8 * rows)))


def _workers(device):
    grid = device.compute_with_storage_grid_size()
    return grid, min(grid.x * grid.y, int(os.getenv("INKLING_ATTN_ROW_WORKERS", str(grid.x * grid.y))))


def fits(q, rel, table, k_cache, v_cache, position, pages, sink, bundle, gate_offset):
    import ttnn
    interleaved = lambda t: t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED  # noqa: E731
    return (tuple(q.shape) == (1, 1, 24, 128) and q.dtype == ttnn.bfloat16 and q.layout == ttnn.TILE_LAYOUT
            and tuple(rel.shape) == (1, 1, 24, 16) and rel.dtype == ttnn.float32 and interleaved(rel)
            and table_fits(table)
            and tuple(k_cache.shape)[1:] == (8, 64, 128) and tuple(v_cache.shape) == tuple(k_cache.shape)
            and k_cache.dtype == v_cache.dtype and k_cache.dtype in (ttnn.bfloat16, ttnn.bfloat8_b)
            and interleaved(k_cache) and interleaved(v_cache)
            and 1 <= k_cache.shape[0] <= 32
            and tuple(position.shape) == (1, 1) and position.dtype == ttnn.int32
            and tuple(pages.shape) == (1, k_cache.shape[0]) and pages.dtype == ttnn.int32
            and tuple(sink.shape) == (24, 1) and sink.dtype == ttnn.bfloat16 and interleaved(sink)
            and bundle.dtype == ttnn.float32 and interleaved(bundle)
            and 32 * gate_offset + 24 * 128 <= bundle.shape[-1])


def _accessor(t):
    import ttnn
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def fits_many(rows, gate_offset):
    """rows: per request (q, rel, table, k cache, v cache, position, pages, sink, bundle). Whether one program can
    take them all: each fits, all have the same tensor layouts (one set of compile-time arguments) and the device
    has 8 workers per request at least."""
    if not 1 <= len(rows) <= 32 or not all(fits(*row, gate_offset) for row in rows):
        return False
    first = [_accessor(t) for t in rows[0]]
    if any([_accessor(t) for t in row] != first or row[3].shape[0] != rows[0][3].shape[0]
           or row[3].dtype != rows[0][3].dtype or is_shifted(row[2]) != is_shifted(rows[0][2]) for row in rows[1:]):
        return False
    _, workers = _workers(rows[0][0].device())
    return splits(len(rows), workers) is not None


def attend(q, rel, table, k_cache, v_cache, position, pages, sink, bundle, gate_offset, scale, out=None):
    """The gated row [1,1,1,3072] bf16 of one request (allocated unless `out` is given)."""
    return attend_many([(q, rel, table, k_cache, v_cache, position, pages, sink, bundle)], gate_offset, scale, out)


def chunks_of(count, workers):
    """(first, end) of the consecutive groups of requests that one program each takes, when `count` requests need
    more than `workers` cores in one: each group as many of the remaining requests as fit (at least 8 workers a
    request), so that the last, smaller group gets more workers per KV head."""
    groups, first = [], 0
    while first < count:
        size = count - first
        while size > 1 and splits(size, workers) is None:
            size -= 1
        if splits(size, workers) is None:
            raise ValueError(f"attn_row: a request needs 8 workers, the device has {workers}")
        groups.append((first, first + size))
        first += size
    return groups


def fits_chunks(rows, gate_offset):
    """fits_many for programs of consecutive groups of requests (attend_chunks): the same layouts for all, at most 32
    requests (the rows of the output tiles), each request's 8 workers."""
    if not 1 <= len(rows) <= 32 or not all(fits(*row, gate_offset) for row in rows):
        return False
    first = [_accessor(t) for t in rows[0]]
    if any([_accessor(t) for t in row] != first or row[3].shape[0] != rows[0][3].shape[0]
           or row[3].dtype != rows[0][3].dtype or is_shifted(row[2]) != is_shifted(rows[0][2]) for row in rows[1:]):
        return False
    _, workers = _workers(rows[0][0].device())
    return splits(1, workers) is not None


def attend_chunks(rows, gate_offset, scale, out=None):
    """attend_many of R requests as one program if their workers fit the device, else as consecutive groups
    (chunks_of), one program each, into the rows of one output [1,1,R,3072]. A request's arithmetic depends only on
    its workers per KV head."""
    import ttnn

    if len(rows) > 1 and os.getenv("INKLING_ATTN_WAVES") == "joined":
        from . import attn_waves, attn_row as kernel
        if out is None:
            out = attn_waves.allocate(rows)
        return attn_waves.execute(kernel, rows, gate_offset, scale, out)
    groups = chunks_of(len(rows), _workers(rows[0][0].device())[1])
    if len(groups) == 1:
        return attend_many(rows, gate_offset, scale, out=out)
    if out is None:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, len(rows), 24 * 128)), ttnn.bfloat16,
                                             ttnn.TILE_LAYOUT, rows[0][0].device(), ttnn.DRAM_MEMORY_CONFIG)
    for first, end in groups:
        attend_many(rows[first:end], gate_offset, scale, out=out, first_row=first)
    return out


def verify_pairs(rows, *, wave=False):
    """Only the two consecutive verification queries of a single shared ring may be packed.
    Each pair has its own stream, two sink buffers and possibly two different page maps."""
    # Apply the threshold to the complete visit. A physical wave can be
    # smaller and must still check the pairing and KV ownership below.
    if not rows or len(rows) % 2 or (not wave and not 0 < int(os.getenv("INKLING_VERIFY_PAIRS", "0")) <= len(rows)):
        return False
    seen = set()
    for a, b in zip(rows[::2], rows[1::2]):
        if not is_shifted(a[2]) or any(a[j].buffer_address()!=b[j].buffer_address() for j in (2,3,4)):
            return False
        if a[3].buffer_address() in seen:
            return False
        seen.add(a[3].buffer_address())
    return True


def window_workers(device):
    """Pack eight KV heads in a physical 4 x 2 rectangle per pair, avoiding harvested columns."""
    from .worker_grid import decode_workers
    key = id(device)
    if key not in _RECT_CACHE:
        grid = device.compute_with_storage_grid_size()
        free = {}
        for c in decode_workers(grid.x, grid.x * grid.y)[0]:
            p = device.worker_core_from_logical_core(c)
            free[p.x, p.y] = c
        choices = []
        for x, y in sorted(free, key=lambda xy: (xy[1], xy[0])):
            block = [(x + i % 4, y + i // 4) for i in range(8)]
            if all(coord in free for coord in block):
                choices.extend(free.pop(coord) for coord in block)
        _RECT_CACHE[key] = device, choices
    return _RECT_CACHE[key][1]


def read_panel_rows(rows, paired):
    """Use head slices for unpaired waves where their smaller transfers help."""
    return not paired and rows >= 3 and os.getenv("INKLING_PANEL_ROWS") == "1"


def verification_groups(clusters, max_peers, wide):
    """Split a single eight-row ring into subsets supported by peer.hpp.

    Group membership requires the same physical K and V. Each worker also
    checks its peers' live windows and page IDs before exchanging tiles.
    """
    colocate = False
    groups = list(clusters.values())
    if wide and len(groups) == 1 and len(groups[0]) == 8:
        if wide not in (2, 4):
            raise ValueError("INKLING_VERIFY_RING_GROUP must be 0, 2 or 4")
        group = groups[0]
        groups = [group[i:i + wide] for i in range(0, 8, wide)]
        max_peers = wide
        colocate = True
    span = max((len(ids) for ids in groups if 2 <= len(ids) <= max_peers), default=0)
    peers = {r: group for group in groups if len(group) == span for r in group}
    return span, peers, colocate


def attend_many(rows, gate_offset, scale, out=None, first_row=0, *, second=None, partitions=None, paired=False):
    """The gated rows [1,1,R,3072] bf16 of R requests (rows as fits_many), row r of request r; allocated unless
    `out` is given. Rows R..31 of the output tiles are not written. first_row: request r writes row first_row + r of
    `out` (which then has at least first_row + R rows), for the groups of attend_chunks."""
    import ttnn

    if paired and not verify_pairs(rows, wave=True):
        raise ValueError("Packed queries must be complete two-row verification pairs")
    stride = 2 if paired else 1
    R = len(rows) // stride
    device = rows[0][0].device()
    grid, budget = _workers(device)
    S = splits(R, budget) if partitions is None else partitions
    if S not in SPLITS or 8 * R * S > budget:
        raise ValueError(f"attn_row: {R} requests need {8 * R} workers at least")
    distributed = panel_workers(R, budget, S, paired, int(os.getenv("INKLING_ATTN_ROW_PANELS") or 0))
    panels = S != distributed
    S = distributed
    consts = constants(device)
    if out is None:
        if first_row:
            raise ValueError("attn_row: rows past the first need the output they belong to")
        out = ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, len(rows), 24 * 128)), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                             device, ttnn.DRAM_MEMORY_CONFIG)
    from .attn_waves import destinations
    targets = destinations(out, second, first_row, len(rows))
    per_request = 8 * S
    # Row-major workers; with INKLING_DECODE_RECTANGLES=1 (the served profiles) as a few rectangles of cores, which
    # the dispatcher addresses at once instead of core by core.
    from .worker_grid import decode_workers
    schedule = os.getenv("INKLING_SLIDING_IO", "0")
    coords, cores = decode_workers(grid.x, per_request * R)
    coords = list(coords)
    line = False
    if schedule in ("line", "fan", "copy") and paired and S == 1:
        from .worker_grid import routed_worker_ranges
        tiles = window_workers(device)
        if len(tiles) >= R * 8:
            coords = tiles[:R * 8]
            cores = routed_worker_ranges(coords, True)
            line = True
    # Match by physical cache, even when a fixed worker budget cuts a
    # verification block in half. Unpaired rows read privately. Each reader
    # checks live page identities and its window before writing to a peer.
    clusters = {}
    max_peers = 4 if R == 4 and os.getenv("INKLING_VERIFY_FOUR") == "1" else 3
    if not paired and os.getenv("INKLING_VERIFY_SHARE_KV") == "1" and (
            (2 <= R <= max_peers and S >= 3) or os.getenv("INKLING_MTP_GROUP_KV") == "1"):
        for r, (_, _, _, k, v, *_) in enumerate(rows):
            clusters.setdefault((k.buffer_address(), v.buffer_address()), []).append(r)
    wide = int(os.getenv("INKLING_VERIFY_RING_GROUP") or 0) if R == 8 else 0
    span, peers, colocate = verification_groups(clusters, max_peers, wide)
    share = bool(peers)
    if colocate:
        # Keep corresponding KV heads adjacent. This only changes physical
        # placement. Query order, reduction order and destinations are fixed.
        coords = [coords[local * R + r] for r in range(R) for local in range(per_request)]
    places = [device.worker_core_from_logical_core(c) for c in coords]
    exchange = line and schedule in ("fan", "copy")
    if os.getenv("INKLING_WINDOW_DIAG") == "1" and schedule in ("fan", "copy"):
        key = (schedule, S, R, paired, line, exchange)
        if key not in _CONFIG_RECORD:
            print("[window]", key, [(p.x, p.y) for p in places[:8]], flush=True)
            _CONFIG_RECORD.add(key)
    inputs = [(q, rel, table, k, v, position, pages, consts, sink, bundle)
              for q, rel, table, k, v, position, pages, sink, bundle in rows]
    reader_ct = [S, EXTENT, 64, rows[0][3].shape[0], MAX_TILES, gate_offset]
    for t in inputs[0]:
        reader_ct += _accessor(t)
    slots = most_partials(1 if panels else S)
    mode = os.getenv("INKLING_ATTN_DUPLEX")
    duplex = mode == "1" or (mode == "auto" and R >= 3)
    reader_rt, writer_rt, compute_rt = [], [], []
    for r, request in enumerate(inputs[::stride]):
        addresses = [t.buffer_address() for t in request]
        address, row = targets[stride*r]
        if paired:
            other = [t.buffer_address() for t in inputs[2*r+1]]
        for local in range(per_request):
            i = r * per_request + local
            g, s = divmod(local, S)
            lead = places[r * per_request + g * S]
            rt = [g, s, *addresses]
            if paired:
                rt.extend(other)
                if exchange:
                    rt.extend([places[r * 8].x, places[r * 8].y])
            if share:
                group = peers.get(r)
                rt.append(group.index(r) if group else span)
                others = [t for t in group if t != r] if group else [r] * (span - 1)
                for t in others:
                    peer = places[t * per_request + local]
                    rt.extend([peer.x, peer.y, rows[t][5].buffer_address(), rows[t][6].buffer_address()])
            reader_rt.append((coords[i], rt))
            wr = [s, lead.x, lead.y, address, g, row]
            if paired:
                wr.extend([addresses[4], *targets[2*r+1]])
            elif duplex:
                wr.extend([addresses[4], 0, 0, 0, 0, 0, *rt[12:]])
            writer_rt.append((coords[i], wr))
            compute_rt.append((coords[i], [s]))
    writer_ct = [slots] + _accessor(out)
    if duplex:
        writer_ct += _accessor(rows[0][4])
    compute_ct = [S, f32_bits(scale), MAX_TILES]

    cfg = ttnn.ComputeConfigDescriptor()
    # INKLING_ATTN_ROW_FIDELITY: HiFi3 (default) is as exact as HiFi4 here on the simulator (3.0e-3 against
    # 3.0e-3 relative L2 at position 470); HiFi2 is not (1.9e-2)
    cfg.math_fidelity = getattr(ttnn.MathFidelity, os.getenv("INKLING_ATTN_ROW_FIDELITY", "HiFi3"))
    cfg.fp32_dest_acc_en = True
    cfg.dst_full_sync_en = True
    cfg.math_approx_mode = False
    from .rownorm import _vector_unpack_mode
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for cb in (CB_RECV, CB_SINK, CB_GATE):                      # copied into Dest as float32
        modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)

    def cb(index, tiles, dtype, page):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)
        return ttnn.CBDescriptor(total_size=tiles * page, core_ranges=cores, format_descriptors=[fmt])

    F32, BF16 = 4096, 2048
    # A worker with more than one chunk (S <= 3) reads the next chunk's operands while it computes this one.
    ahead = 2 if any(chunks(count_of(EXTENT // 32 + 1, x, S)) > 1 for x in range(S)) else 1
    # The shifted table: the reader fills CB_WIN (as far ahead as the keys); CB_T and CB_SH stay unused.
    shifted = is_shifted(rows[0][2])
    if any(is_shifted(row[2]) != shifted for row in rows):
        raise ValueError("attn_row: the rows of one program take one form of the table")
    win_pages = MAX_TILES * ahead if shifted else MAX_TILES
    # One worker per head. The two phases can share a contiguous bias
    # window and a single local reduction buffer, leaving room to retain KV.
    retain = (exchange and duplex and shifted and not share and schedule == "fan"
              and rows[0][3].dtype == ttnn.bfloat16 and os.getenv("INKLING_WINDOW_ROWS") == "1"
              and os.getenv("INKLING_WINDOW_PIPE") == "1" and os.getenv("INKLING_WINDOW_RETAIN") == "1")
    if exchange:
        win_pages = (1 if retain else 2) * MAX_TILES * chunks(EXTENT // 32 + 1)
    defines = [("ATTN_TABLE_SHIFTS", str(win_pages))] if shifted else []
    if panels:
        defines.append(("ATTN_KEEP_PANELS", "1"))
    if paired:
        defines.append(("ATTN_TWO_ROWS", str(slots)))
    data_defines = defines + ([("SHARE_KV", str(span))] if share else [])
    cache_dtype = rows[0][3].dtype
    if any(t.dtype != cache_dtype for row in rows for t in row[3:5]):
        raise ValueError("Every sliding cache in a launch must have the same dtype")
    cache_bytes = {ttnn.bfloat16: BF16, ttnn.bfloat8_b: 1088}[cache_dtype]
    if paired and (S == 1 or panels) and os.getenv("INKLING_WINDOW_EXTEND") == "1":
        data_defines.append(("ATTN_WINDOW_EXTEND", "1"))
    if exchange:
        data_defines.append(("ATTN_WINDOW_FAN", "1" if schedule == "fan" else "2"))
    # Each worker only consumes three query heads. For an unpaired wave
    # with at least three rows, fetch those slices and the matching relative
    # and sink values. This uses the same offsets as the paired reader.
    if read_panel_rows(R, paired):
        data_defines.append(("ATTN_WINDOW_ROWS", "1"))
    if exchange and os.getenv("INKLING_WINDOW_ROWS") == "1":
        data_defines.append(("ATTN_WINDOW_ROWS", "1"))
        if (duplex and schedule == "fan" and cache_dtype == ttnn.bfloat16
                and os.getenv("INKLING_WINDOW_PIPE") == "1"):
            data_defines.append(("ATTN_WINDOW_PIPE", "1"))
    if cache_dtype == ttnn.bfloat8_b:
        data_defines.append(("ATTN_CACHE_BFP8", "1"))
    if duplex:
        data_defines.append(("ATTN_DUPLEX", "1"))
    if retain:
        option = ("ATTN_WINDOW_RETAIN", "1")
        data_defines.append(option)
        defines.append(option)
    extra = (span - 1) * 256 if share else 0
    if paired:
        extra += 4 * BF16 + F32 + BF16 + 256
    # A reader can forward into another worker's circular buffer. Keep all
    # of the local window resident so its producer cannot lap that consumer.
    kv_depth = max(chunks(count_of(EXTENT // 32 + 1, x, S)) for x in range(S)) if share else ahead
    if retain:
        kv_depth = chunks(EXTENT // 32 + 1)
    if share and panels:
        kv_depth = (slots + S - 1) // S
    buffers = [cb(CB_Q, 4, ttnn.bfloat16, BF16), cb(CB_R, 1, ttnn.float32, F32),
               cb(CB_K, 4 * MAX_TILES * kv_depth, cache_dtype, cache_bytes), cb(CB_V, 4 * MAX_TILES * kv_depth, cache_dtype, cache_bytes),
               cb(CB_T, 1 if shifted else (MAX_TILES + 1) * ahead, ttnn.float32, F32),
               cb(CB_SH, 1 if shifted else 2, ttnn.float32, F32),
               cb(CB_WIN, win_pages, ttnn.float32, F32), cb(CB_MASK, 2, ttnn.float32, F32),
               cb(CB_E0, 1, ttnn.float32, F32), cb(CB_P, MAX_TILES, ttnn.bfloat16, BF16),
               cb(CB_O, 4 * ahead, ttnn.float32, F32), cb(CB_ML, ahead, ttnn.float32, F32),
               cb(CB_RECV, (1 if retain else stride) * 5 * slots, ttnn.float32, F32), cb(CB_SINK, 1, ttnn.float32, F32),
               cb(CB_GATE, 4, ttnn.float32, F32), cb(CB_OUT, 4, ttnn.bfloat16, BF16),
               cb(CB_INFO, 1, ttnn.uint32, 64), cb(CB_SCRATCH, 1, ttnn.uint32, 4 * BF16 + F32 + BF16 + 256 + extra),
               cb(CB_WINFO, 1, ttnn.uint32, 64)]
    kernel = lambda name, ct, rt, config, defines=(): ttnn.KernelDescriptor(  # noqa: E731
        kernel_source=str(_KDIR / name), core_ranges=cores, compile_time_args=ct, runtime_args=rt,
        defines=list(defines), config=config)
    kernels = [kernel("read.cpp", reader_ct, reader_rt, ttnn.ReaderConfigDescriptor(), data_defines),
               kernel("write.cpp", writer_ct, writer_rt, ttnn.WriterConfigDescriptor(),
                      data_defines if (duplex or paired or panels) else ()),
               kernel("compute.cpp", compute_ct, compute_rt, cfg, defines)]
    semaphores = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0)
                  for i in range(5 if share else (4 if exchange else stride))]
    tensors = [t for request in inputs for t in request]
    outputs = [out] if second is None else [out, second]
    ttnn.generic_op([*tensors, *outputs], ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers, semaphores=semaphores))
    return out


def request_rows(attentions, heads, bundles, contexts):
    """The rows of attend_many for one grouped sliding visit, or None: per slot its attention, prepared heads
    (q, relative heads, k, v), Q bundle and (position, page table)."""
    rows = []
    for attention, head, bundle, (position, pages) in zip(attentions, heads, bundles, contexts, strict=True):
        table = layer_table(attention.weights)
        if table is None or head is None or bundle is None or position is None or pages is None:
            return None
        rows.append((head[0], head[1], table, attention.kv_cache[0], attention.kv_cache[1], position, pages,
                     attention.sink_buf, bundle))
    return rows


def reference(q, rel, table_t, k_cache, v_cache, pos, pages, sink_z, gate_pre, scale):
    """float64 host reference with the program's definition. q [24,128], rel [24,16], table_t [16,E] (as
    table_host, i.e. already /scale), caches [P,8,64,128], pos (local), pages list, sink_z [24] (z units),
    gate_pre [3072]. Returns the gated row [3072] before the bf16 rounding."""
    import torch
    E = table_t.shape[-1]
    lo = max(0, pos - E + 1)
    t = torch.arange(lo, pos + 1)
    keys = torch.stack([k_cache[pages[int(x) // 64], :, int(x) % 64] for x in t]).double()      # [n, 8, 128]
    vals = torch.stack([v_cache[pages[int(x) // 64], :, int(x) % 64] for x in t]).double()
    cols = (E - 1 - pos + t).long()                                                              # table columns
    out = torch.zeros(24, 128, dtype=torch.float64)
    for h in range(24):
        g = h // 3
        z = keys[:, g] @ q[h].double() + rel[h].double() @ table_t[:, cols].double()
        logits = torch.cat([scale * z, torch.tensor([scale * float(sink_z[h])], dtype=torch.float64)])
        p = torch.softmax(logits, 0)[:-1]
        out[h] = p @ vals[:, g]
    gate = torch.sigmoid(gate_pre.double().reshape(24, 128))
    return (out * gate).reshape(-1)
