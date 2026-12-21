"""Per-head clip or norm of a projection output, with the short-conv tap sum in front, as ONE device program.

    y      = x [* w] [+ sum_j state_j * w_state_j]          x: [1,1,1,H*hd] f32 row, read as [H, hd]
                                                             (or H*hd values of a wider row, from tile x_tile)
    s_h    = min(thr / (||y_h|| + 1e-6), 1)   (mode "clip")  or  rsqrt(mean(y_h^2) + eps)   (mode "rms")
    out    = y * s_h                                         [1,1,H,hd], float32 or bfloat16
    state  <- [x, state_0, ..., state_{n-2}]                 in place, when there is a state

Covers, in decode: K and V (static short conv -> reshape -> l2_clip / rms_norm -> bf16), the Q clip and the
rel-bias clip (no state). Replaces 7 to 14 ttnn ops per call, including the state's slice + concat + assign.

Scope: one row in, H <= 32 heads, hd a multiple of 16 and at most 128, static taps only (the dynamic conv of the
full-attention layers is not covered), one core, interleaved tensors. The output is interleaved; a consumer that
needs a sharded layout still needs its own conversion.
"""
import os
import struct

import numpy as np

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "headrows")

CB_X, CB_W, CB_STATE, CB_WSTATE, CB_Y, CB_STAT, CB_OUT, CB_SCRATCH, CB_TAU = range(9)
NUM_CBS = int(os.environ.get("ROWNORM_NUM_CBS", "64"))   # same knob as rownorm.py


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def n_tiles(hd):
    return (hd + 31) // 32


def short_conv_taps(static_weight, k):
    """ShortConvolution's decode taps with the residual scale folded in, as numpy: (w_cur [C], w_state [k-1, C]).

    Mirrors tt/attention/operations.py: w4[j] is kernel tap j (conv1d flips the kernel), scale = 1/sqrt(k+1),
    out = sum_j w_state[j] * x[t-1-j] + w_cur * x[t]  with  w_cur = (w4[k-1] + 1) * scale,  w_state[j] = w4[k-2-j] * scale.
    """
    w = static_weight.detach().float().cpu().numpy() if hasattr(static_weight, "detach") else np.asarray(static_weight)
    w4 = np.ascontiguousarray(w.astype(np.float32).reshape(-1, k).T)            # [k, C]
    scale = np.float32(1.0 / np.sqrt(k + 1.0))
    return (w4[k - 1] + np.float32(1.0)) * scale, w4[: k - 1][::-1].copy() * scale


class HeadRows:
    """mode: "clip" (param = threshold) or "rms" (param = eps). w: optional [H*hd] values. w_state: optional
    [n, H*hd] taps for the n previous inputs, most recent first; with it the object owns a persistent state
    [1,n,H,hd] that every call advances. out_dtype: ttnn.float32 (default) or ttnn.bfloat16. out_memory_config:
    where the output goes (default interleaved DRAM)."""

    def __init__(self, mesh_device, H, hd, mode, param, w=None, w_state=None, out_dtype=None, core=(0, 0),
                 clip_eps=1e-6, debug_stat=False, out_memory_config=None):
        import torch
        import ttnn

        from .rownorm import _vector_unpack_mode

        assert 1 <= H <= 32 and hd % 16 == 0 and 16 <= hd <= 128, f"headrows: unsupported H={H}, hd={hd}"
        assert mode in ("clip", "rms")
        self.device, self.H, self.hd, self.mode = mesh_device, H, hd, mode
        self.nt = n_tiles(hd)
        self.out_dtype = out_dtype or ttnn.float32
        assert self.out_dtype in (ttnn.float32, ttnn.bfloat16), "headrows: output is float32 or bfloat16"
        self.elem_bytes = 4 if self.out_dtype == ttnn.float32 else 2
        self.params = (f32_bits(param), f32_bits(clip_eps)) if mode == "clip" else (f32_bits(1.0 / hd), f32_bits(param))
        c = ttnn.CoreCoord(*core)
        self.core, self.cores = core, ttnn.CoreRangeSet([ttnn.CoreRange(c, c)])

        def dev(a, shape, dtype=ttnn.float32, memory_config=None):
            t = torch.from_numpy(np.ascontiguousarray(np.asarray(a, dtype=np.float32).reshape(shape)))
            return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                                   memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG)

        as_np = lambda a: a.detach().float().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)  # noqa: E731
        self.w = None if w is None else dev(as_np(w), (1, 1, H, hd))
        self.n_state, self.w_state, self.state = 0, None, None
        if w_state is not None:
            ws = as_np(w_state).reshape(-1, H * hd)
            self.n_state = ws.shape[0]
            self.w_state = dev(ws, (1, self.n_state, H, hd))
            self.state = dev(np.zeros((self.n_state, H * hd)), (1, self.n_state, H, hd))
        # Only its spec is used, to allocate outputs of the right shape, dtype and memory layout. out_memory_config
        # may be sharded (the writer addresses the output through a TensorAccessor); compile-checked, not yet on a card.
        # The template tensor itself is freed again: with a sharded config it would sit in one core's L1 for good,
        # and the model builds a few hundred of these objects.
        like = dev(np.zeros(H * hd), (1, 1, H, hd), self.out_dtype, out_memory_config)
        self._out_spec = like.spec
        ttnn.deallocate(like)

        self.defines = ([("HEADROWS_HAS_W", "1")] if self.w is not None else []) + \
                       ([("HEADROWS_HAS_STATE", "1")] if self.n_state else []) + \
                       ([("HEADROWS_DEBUG_STAT", "1")] if debug_stat else [])
        self.cbs = self._buffers(ttnn, self.nt)

        cfg = ttnn.ComputeConfigDescriptor()
        cfg.math_fidelity = ttnn.MathFidelity.HiFi4
        cfg.math_approx_mode = False
        cfg.fp32_dest_acc_en = True
        modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
        for cb in (CB_X, CB_W, CB_STATE, CB_WSTATE, CB_Y, CB_STAT, CB_TAU):  # every float32 buffer that is unpacked
            modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)
        self.compute_cfg = cfg

    def _buffers(self, ttnn, nt):
        """The program's circular buffers on self.cores with nt tiles per [H, hd] matrix (1: dense tiles)."""
        f32_tile = 32 * 32 * 4
        cbs = [self._cb(ttnn, CB_X, nt, ttnn.float32, f32_tile), self._cb(ttnn, CB_STAT, 1, ttnn.float32, f32_tile),
               self._cb(ttnn, CB_OUT, nt, self.out_dtype, 32 * 32 * self.elem_bytes)]
        if self.w is not None:
            cbs.append(self._cb(ttnn, CB_W, nt, ttnn.float32, f32_tile))
        if self.n_state:
            cbs += [self._cb(ttnn, cb, self.n_state * nt, ttnn.float32, f32_tile) for cb in (CB_STATE, CB_WSTATE)]
        if self.w is not None or self.n_state:
            cbs.append(self._cb(ttnn, CB_Y, nt, ttnn.float32, f32_tile))
        return cbs

    def dense(self, heads):
        """INKLING_HEADROWS_DENSE=1 (read at every call): a program over 8 heads of 128 keeps each [8, 128] matrix
        as one tile in L1 (reader.cpp) and computes on it alone, instead of four tiles with 8 of 32 rows used."""
        return (os.getenv("INKLING_HEADROWS_DENSE") == "1" and heads == 8 and self.hd == 128
                and ("HEADROWS_DEBUG_STAT", "1") not in self.defines)

    def _cb(self, ttnn, index, tiles, dtype, page):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)
        return ttnn.CBDescriptor(total_size=tiles * page, core_ranges=self.cores, format_descriptors=[fmt])

    def _rt(self, ttnn, args):
        r = ttnn.RuntimeArgs()
        r[self.core[0]][self.core[1]] = list(args)
        return r

    def fits(self, x, x_tile=0):
        """x_tile: first tile of this program's row inside x: 0 for a row of H*hd values, a tile index when x is a
        wider row that holds several projections side by side (the Q bundle; its first part also starts at 0)."""
        import ttnn

        shape_ok = len(x.shape) == 4 and tuple(x.shape)[:3] == (1, 1, 1) and x.shape[-1] >= 32 * x_tile + self.H * self.hd
        return (shape_ok and x_tile >= 0 and x.dtype == ttnn.float32 and
                x.layout == ttnn.TILE_LAYOUT and x.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED)

    def descriptor(self, x, out, x_tile=0, rows=None, core=None, cache=None, tau=None):
        """rows=(r, n): only heads r .. r+n-1; the rest of the output is left alone. Its reads start at tile
        x_tile + r*hd/32 of x. The n rows must lie in one half of the tile (see reader.cpp).
        core=(x, y): run on that worker instead of the object's own (for the other parts of the heads).
        cache=(cache, position, pages): also write the rows into that paged cache [pages, H, block, hd] (bf16) at
        the position's page and row, as paged_update_cache does (writer.cpp, HEADROWS_CACHE_ROW).
        tau=(table, position): multiply every head by the table's value at the position (the full-attention
        log scale; tau_table, tau_fits)."""
        import ttnn

        if core is not None and tuple(core) != tuple(self.core):
            c = ttnn.CoreCoord(*core)
            moved = ttnn.CoreRangeSet([ttnn.CoreRange(c, c)])
            own = (self.core, self.cores, self.cbs)
            self.core, self.cores = tuple(core), moved
            self.cbs = [ttnn.CBDescriptor(total_size=cb.total_size, core_ranges=moved,
                                          format_descriptors=list(cb.format_descriptors)) for cb in own[2]]
            try:
                return self.descriptor(x, out, x_tile, rows, cache=cache, tau=tau)
            finally:
                self.core, self.cores, self.cbs = own

        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        addr = lambda t: 0 if t is None else t.buffer_address()  # noqa: E731
        H, defines = self.H, list(self.defines)
        if rows is not None and tuple(rows) != (0, self.H):
            first, H = rows
            if not (H >= 1 and first + H <= self.H and (first * self.hd) % 32 == 0
                    and (first == 0 or first % 16 + H <= 16)):
                raise ValueError(f"headrows: heads {first}..{first + H - 1} are not a part this program can take")
            defines.append(("HEADROWS_ROW0", str(first)))
            x_tile += first * self.hd // 32
        dense = self.dense(H)
        if dense:
            defines.append(("HEADROWS_DENSE", "1"))
            if os.getenv("INKLING_LIVE_SCALES") == "1":
                defines.append(("INKLING_BAND_SCALE", "1"))
        reader_cta = [CB_X, CB_W, CB_STATE, CB_WSTATE, H, self.hd, self.n_state] + acc(x)
        if self.w is not None:
            reader_cta += acc(self.w)
        if self.n_state:
            reader_cta += acc(self.state) + acc(self.w_state)
        writer_cta = [CB_OUT, H, self.hd, self.elem_bytes] + acc(out)
        writer_rt = [addr(out)]
        writer_defines = list(defines)
        cbs = self._buffers(ttnn, 1) if dense else self.cbs
        if cache is not None:
            tensor, position, pages = cache
            if not cache_row_fits(self, tensor, position, pages, rows):
                raise ValueError("headrows: the cache row needs bf16 rows of all heads and a bf16 paged cache of them")
            writer_defines.append(("HEADROWS_CACHE_ROW", "1"))
            # a long table (full attention): read only the 64-byte piece with the position's entry (writer.cpp)
            table_bytes = -(-4 * pages.shape[-1] // 64) * 64 if pages.shape[-1] <= 128 else 0
            writer_cta += [CB_SCRATCH, int(tensor.shape[2]), table_bytes] + acc(tensor) + acc(position) + acc(pages)
            writer_rt += [addr(tensor), addr(position), addr(pages)]
            cbs = list(cbs) + [self._cb(ttnn, CB_SCRATCH, 1, ttnn.float32, 64 + (table_bytes or 64))]
        compute_cta = [CB_X, CB_W, CB_STATE, CB_WSTATE, CB_Y, CB_STAT, CB_OUT, H, self.hd, self.n_state,
                       0 if self.mode == "clip" else 1, *self.params]
        reader_rt = [addr(x), addr(self.w), addr(self.state), addr(self.w_state), x_tile]
        if tau is not None:
            table, position = tau
            if not tau_fits(table, position):
                raise ValueError("headrows: tau needs the float32 table of tau_table and an int32 [1,1] position")
            defines.append(("HEADROWS_TAU", "1"))
            reader_cta += [CB_TAU, table_positions(table)] + acc(table) + acc(position)
            reader_rt += [addr(table), addr(position)]
            compute_cta.append(CB_TAU)
            cbs = list(cbs) + [self._cb(ttnn, CB_TAU, 1, ttnn.float32, 32 * 32 * 4)]
        FILE = ttnn.KernelDescriptor.SourceType.FILE_PATH
        src = lambda name: os.path.join(_KDIR, name)  # noqa: E731
        reader = ttnn.KernelDescriptor(
            kernel_source=src("reader.cpp"), source_type=FILE, core_ranges=self.cores, compile_time_args=reader_cta,
            defines=defines, runtime_args=self._rt(ttnn, reader_rt), config=ttnn.ReaderConfigDescriptor())
        writer = ttnn.KernelDescriptor(
            kernel_source=src("writer.cpp"), source_type=FILE, core_ranges=self.cores, compile_time_args=writer_cta,
            defines=writer_defines, runtime_args=self._rt(ttnn, writer_rt), config=ttnn.WriterConfigDescriptor())
        compute = ttnn.KernelDescriptor(
            kernel_source=src("compute.cpp"), source_type=FILE, core_ranges=self.cores, compile_time_args=compute_cta,
            defines=defines, runtime_args=[], config=self.compute_cfg)
        return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)

    def __call__(self, x, out=None, x_tile=0, tau=None):
        import ttnn

        assert self.fits(x, x_tile), \
            f"headrows: expected a float32 tile-layout interleaved row with {self.H * self.hd} values from tile {x_tile}, got {tuple(x.shape)}"
        if out is None:
            out = ttnn.allocate_tensor_on_device(self._out_spec, self.device)
        io = [t for t in (x, self.w, self.state, self.w_state) if t is not None] + list(tau or ()) + [out]  # output last
        return ttnn.generic_op(io, self.descriptor(x, out, x_tile, tau=tau))

    def load_state(self, conv_state):
        """Take over a ShortConvolution state [1,1,n,H*hd] (e.g. after prefill): same values, head-rows shape."""
        import ttnn

        ttnn.assign(ttnn.reshape(conv_state, (1, self.n_state, self.H, self.hd)), self.state)


_TAU_TABLES = {}


def tau_values(n_positions, n_floor, alpha):
    """tau(p) = 1 + alpha * log(max((p + 1) / n_floor, 1)) for p = 0 .. n_positions-1, float32, computed as the
    reference computes it (positions + 1 as float32, divided, clamped, logarithm, scaled, plus one)."""
    import torch

    effective = (torch.arange(n_positions, dtype=torch.int64) + 1).to(torch.float32)
    return 1.0 + float(alpha) * torch.log(torch.clamp(effective / float(n_floor), min=1.0))


def tau_table(device, n_positions, n_floor, alpha):
    """The full-attention log scale of every position below n_positions as a float32 row-major DRAM tensor
    [ceil(n/16), 16]: one 64-byte page per 16 positions, so the head program reads one aligned page. One table per
    device and geometry, shared by every layer that asks for it."""
    import torch
    import ttnn

    key = (id(device), int(n_positions), float(n_floor), float(alpha))
    table = _TAU_TABLES.get(key)
    if table is None:
        values = tau_values(n_positions, n_floor, alpha)
        rows = -(-int(n_positions) // 16)
        padded = torch.cat([values, values[-1:].expand(rows * 16 - int(n_positions))]).reshape(rows, 16)
        table = ttnn.from_torch(padded.contiguous(), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _TAU_TABLES[key] = table
    return table


def table_positions(table):
    """Positions a tau table holds, the padding included (it repeats the last value; positions past the table
    read its last value too)."""
    return int(table.shape[0]) * 16


def tau_fits(table, position):
    """Whether the head program can read tau from this table at this position: the table of tau_table and an
    int32 [1,1] row-major DRAM position (the decode trace's input)."""
    import ttnn

    def plain(t, layout):
        return (t.layout == layout and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
                and t.memory_config().buffer_type == ttnn.BufferType.DRAM)

    return (len(table.shape) == 2 and table.shape[1] == 16 and table.dtype == ttnn.float32
            and plain(table, ttnn.ROW_MAJOR_LAYOUT)
            and tuple(position.shape) == (1, 1) and position.dtype == ttnn.int32 and plain(position, ttnn.ROW_MAJOR_LAYOUT))


def cache_row_fits(head, cache, position, pages, rows=None):
    """Whether head's program can also write its rows into this paged cache (HeadRows.descriptor, cache=...):
    bf16 rows of all H heads in the upper half of the tile, a bf16 tile cache [pages, H, block, hd] in DRAM, an
    int32 position [1,1] and an int32 page table [1, n] (row major; past 128 entries the program reads only the
    piece of the table with the position's entry)."""
    import ttnn

    def plain(t, layout):
        return (t.layout == layout and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
                and t.memory_config().buffer_type == ttnn.BufferType.DRAM)

    return (head.out_dtype == ttnn.bfloat16 and head.H <= 16 and rows in (None, (0, head.H))
            and len(cache.shape) == 4 and tuple(cache.shape)[1::2] == (head.H, head.hd) and cache.shape[2] % 32 == 0
            and cache.dtype == ttnn.bfloat16 and plain(cache, ttnn.TILE_LAYOUT)
            and tuple(position.shape) == (1, 1) and position.dtype == ttnn.int32 and plain(position, ttnn.ROW_MAJOR_LAYOUT)
            and len(pages.shape) == 2 and pages.shape[0] == 1 and pages.shape[1] >= 1
            and pages.dtype == ttnn.int32 and plain(pages, ttnn.ROW_MAJOR_LAYOUT))


def _free_cores(device, taken, count):
    """count workers of the grid that are not in taken, in row order."""
    grid = device.compute_with_storage_grid_size()
    free = [(i % grid.x, i // grid.x) for i in range(grid.x * grid.y) if (i % grid.x, i // grid.x) not in taken]
    if len(free) < count:
        raise ValueError("headrows: not enough free workers for the parts of the query heads")
    return free[:count]


def query_parts(H):
    """INKLING_QUERY_HEAD_PARTS=n (default 1): the query heads' program runs on several workers, each with at most
    ceil(H/n) heads, fewer where a run would cross the middle of the tile (rows 15/16). For 24 heads 2 and 3 give
    three runs of 8, 4 and 6 give six runs of 4. The result is the same bits; only the reads of the row and the
    work per head are spread over more workers. Returns [(first, count)]."""
    n = int(os.environ.get("INKLING_QUERY_HEAD_PARTS", "1"))
    if n <= 1:
        return [(0, H)]
    size = -(-H // n)
    while size > 1 and any(first % 16 + min(size, H - first) > 16 for first in range(0, H, size)):
        size -= 1
    return [(first, min(size, H - first)) for first in range(0, H, size)]


def query_bundle_outputs(bundle, q, relative, sink, sink_buffer, offsets, tau=None):
    """Dispatch three independent consumers of a projected row on disjoint workers. tau=(table, position): the
    query and relative heads are multiplied by the position's log scale (HeadRows.descriptor)."""
    import ttnn

    q_tile, relative_tile, sink_tile = offsets
    q_out = ttnn.allocate_tensor_on_device(q._out_spec, q.device)
    relative_out = ttnn.allocate_tensor_on_device(relative._out_spec, relative.device)
    descriptors = (relative.descriptor(bundle, relative_out, relative_tile, tau=tau),
                   sink.descriptor(bundle, sink_buffer, sink_tile))
    kernels = [kernel for descriptor in descriptors for kernel in descriptor.kernels]
    buffers = [buffer for descriptor in descriptors for buffer in descriptor.cbs]
    parts = query_parts(q.H)
    taken = {tuple(q.core), tuple(relative.core), tuple(getattr(sink, "core", q.core))}
    cores = [tuple(q.core)] + _free_cores(q.device, taken, len(parts) - 1)
    for rows, core in zip(parts, cores):
        descriptor = q.descriptor(bundle, q_out, q_tile, rows=None if len(parts) == 1 else rows, core=core, tau=tau)
        kernels = list(descriptor.kernels) + kernels
        buffers = list(descriptor.cbs) + buffers
    ttnn.generic_op([bundle, q.w, relative.w, *(tau or ()), q_out, relative_out, sink_buffer],
                    ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers))
    return q_out, relative_out


def sliding_key_value(key, value, k_row, v_row):
    """Run the existing static convolutions and head norms on two independent workers."""
    import ttnn

    if key.core == value.core or not key.n_state or not value.n_state:
        raise ValueError("Paired key and value projections require separate workers and convolution histories")
    outputs = [ttnn.allocate_tensor_on_device(h._out_spec, h.device) for h in (key, value)]
    descriptors = [head.descriptor(row, out) for head, row, out in zip((key, value), (k_row, v_row), outputs)]
    buffers = [cb for descriptor in descriptors for cb in descriptor.cbs]
    kernels = [kernel for descriptor in descriptors for kernel in descriptor.kernels]
    tensors = [k_row, key.w, key.state, key.w_state, v_row, value.w, value.state, value.w_state, *outputs]
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers))
    return tuple(outputs)


def normalize_rows(first, second, first_rows, second_rows):
    """normalize_pair for several rows as one program (decode60 round 21, original): row i's two head programs (the
    key clip and the value norm of a full-attention layer, stateless and without a scale) on workers of its own,
    row i of `first_rows` and `second_rows` each. Returns the (first, second) outputs per row."""
    import ttnn

    from .slot_heads import _retarget
    from .worker_grid import routed_worker_ranges

    n = len(first_rows)
    if n < 1 or len(second_rows) != n:
        raise ValueError("Each row needs its key and value rows")
    heads = (first, second)
    if any(t is not None for head in heads for t in (head.w, head.state, head.w_state)):
        raise ValueError("normalize_rows takes head programs without a scale or state")
    device = first.device
    grid = device.compute_with_storage_grid_size()
    if 2 * n > grid.x * grid.y:
        raise ValueError("Two workers per row are required")
    tensors, kernels, buffers, outputs = [], [], [], []
    for block, (head, rows) in enumerate(zip(heads, (first_rows, second_rows))):
        coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(block * n, (block + 1) * n)]
        cores = routed_worker_ranges(coords, True)
        out = [ttnn.allocate_tensor_on_device(head._out_spec, device) for _ in rows]
        descriptor = head.descriptor(rows[0], out[0])
        reads = [(c, [x.buffer_address(), 0, 0, 0, 0]) for c, x in zip(coords, rows)]
        writes = [(c, [dest.buffer_address()]) for c, dest in zip(coords, out)]
        new_kernels, new_buffers = _retarget(descriptor, cores, [reads, writes, []])
        kernels.extend(new_kernels)
        buffers.extend(new_buffers)
        tensors.extend(rows)
        tensors.extend(out)
        outputs.append(out)
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers))
    return list(zip(*outputs))


def normalize_pair(first, second, first_row, second_row, caches=None):
    """Two head programs on two workers of one program, each with its own input row: the per-head key clip and
    value norm of a full-attention layer after its dynamic convolution. Either may carry a scale or a state.
    caches: ((K cache, position, page table), (V cache, position, page table)) to write this token's rows into
    the full-attention caches as well (cache_row_fits), else None."""
    import ttnn

    if first.core == second.core:
        raise ValueError("The two head programs need separate workers")
    heads, rows = (first, second), (first_row, second_row)
    caches = caches or (None, None)
    outputs = [ttnn.allocate_tensor_on_device(head._out_spec, head.device) for head in heads]
    descriptors = [head.descriptor(row, out, cache=cache) for head, row, out, cache in zip(heads, rows, outputs, caches)]
    kernels = [kernel for descriptor in descriptors for kernel in descriptor.kernels]
    buffers = [buffer for descriptor in descriptors for buffer in descriptor.cbs]
    written = [t for cache in caches if cache is not None for t in cache]
    tensors = [*rows, *(t for head in heads for t in (head.w, head.state, head.w_state) if t is not None), *written,
               *outputs]
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers))
    return tuple(outputs)
