"""The row chain behind a decode projection as ONE program on six workers (kernels in row_tail/).

    res  = x * t0 + s0 * t1 + s1 * t2 + s2 * t3 [+ skip]     the short convolution with its history, residual added
    n    = res * rsqrt(mean(res^2) + 1e-6)                    norm of the residual states
    p    = softmax(q . [n, e_0 .. e_{E-1}] / sqrt(D))         the residual mix over the visible states
    m    = p_0 n + sum p_k e_k
    h    = m * rsqrt(mean(m^2) + eps) * w                     the weighted norm in front of the next projection
    u    = m * rsqrt(mean(m^2) + eps)                         or, for a message gate behind the mix, its unit form

Today that is four programs (decode_conv on 72 workers, rownorm on one, bank_fused on six, rownorm on one), with
three rows written to DRAM and read back. Here every worker holds one sixth of the row, all operands of its span
in one float32 Dest, and does the whole chain on the SFPU; the sums over the row travel to worker 0 and the
scalars back, twice.

Arithmetic: float32 throughout, as rownorm and decode_conv have it. The mix differs from bank_fused, which
multiplies on the FPU (operands cut to its narrower source registers): here the products are float32. The order of
the float32 additions differs from the four programs in every stage.

Rows are tile-layout [1,1,1,D] tensors as everywhere in the decode path (two 64-byte pieces per tile carry the
row). The per-layer constants (taps, query, norm weight) are stored once per worker span, see `Spans`.
"""
import os
from pathlib import Path

import numpy as np

from .rownorm import _vector_unpack_mode, f32_bits

_KDIR = Path(__file__).with_suffix("")
CB_IN, CB_STAT, CB_RECV, CB_COEFOUT, CB_COEF, CB_RES, CB_H = range(7)
SHARDS, SPAN = 6, 12                       # workers; row tiles per worker (384 values)
WIDTH = SHARDS * SPAN * 32
MAX_ENTRIES = 4
TILE = 4096


def _tile_words_to_matrix(words):
    """[n, 1024] float32 values in tile memory order -> [32, 32 n] array whose tile-layout bytes are those values."""
    words = np.asarray(words, dtype=np.float32).reshape(-1, 4, 16, 16)
    tiles = np.zeros((words.shape[0], 32, 32), dtype=np.float32)
    tiles[:, :16, :16], tiles[:, :16, 16:], tiles[:, 16:, :16], tiles[:, 16:, 16:] = (words[:, f] for f in range(4))
    return np.concatenate(list(tiles), axis=1)


class Spans:
    """Constant rows cut into worker spans: tile r * rows + j holds values [384 r, 384 r + 384) of row j at its
    start. One 1,536-byte read puts a worker's span of a row where its Dest wants it."""

    def __init__(self, device, rows):
        import torch
        import ttnn

        rows = np.asarray(rows, dtype=np.float32).reshape(-1, WIDTH)
        self.rows = rows.shape[0]
        words = np.zeros((SHARDS, self.rows, 1024), dtype=np.float32)
        words[:, :, :SPAN * 32] = rows.reshape(self.rows, SHARDS, SPAN * 32).transpose(1, 0, 2)
        matrix = _tile_words_to_matrix(words.reshape(-1, 1024))
        self.tensor = ttnn.from_torch(torch.from_numpy(matrix).reshape(1, 1, 32, -1), dtype=ttnn.float32,
                                      layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def enabled():
    """INKLING_ROW_TAIL=1, read at every call."""
    return os.getenv("INKLING_ROW_TAIL") == "1"


def unit_enabled():
    """INKLING_ROW_TAIL_UNIT=1 with the program itself, read at every call: message visits take the mix's unit form
    from the program and the messages' unit forms from one program per loop pass."""
    return enabled() and os.getenv("INKLING_ROW_TAIL_UNIT") == "1"


def exchange_scale(rows, final, unit, stamps):
    """Compute the last norm on all shards for a narrow wave with a second sum."""
    return (2 <= rows <= 8 and (final or unit) and stamps is None
            and os.getenv("INKLING_TAIL_EXCHANGE") == "1")


def banked():
    """INKLING_ROW_TAIL_BANKED=1, read at every call: the row pieces are requested with one state per DRAM bank."""
    return os.getenv("INKLING_ROW_TAIL_BANKED") == "1"


def buildable(device, width):
    """Whether the program exists for this row width on this device: the caller then builds its Spans."""
    return width == WIDTH and device.compute_with_storage_grid_size().x >= SHARDS


def fits(*rows):
    """Float32 tile-layout interleaved DRAM rows of the width the program is built for, all placed alike."""
    import ttnn

    placement = None
    for row in rows:
        memory = row.memory_config()
        if (tuple(row.shape) != (1, 1, 1, WIDTH) or row.dtype != ttnn.float32 or row.layout != ttnn.TILE_LAYOUT
                or memory.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED or memory.buffer_type != ttnn.BufferType.DRAM):
            return False
        here = list(ttnn.TensorAccessorArgs(row).get_compile_time_args())
        if placement is not None and here != placement:
            return False
        placement = here
    return True


READER_MARKS = ("start", "pieces in", "input handed over", "totals at worker 0", "scalars back",
                "totals at worker 0, round 2", "scalars back, round 2", "results ready", "results written")
WRITER_MARKS = ("start", "pieces in", "totals ready", "totals delivered", "scalars ready", "scalars delivered",
                "totals ready, round 2", "totals delivered, round 2", "scalars ready, round 2",
                "scalars delivered, round 2", "results ready", "results written")


def stamp_tensor(device):
    """A zeroed record tensor for run(..., stamps=): per worker one record of 16 clock values from each of its two
    data-movement kernels (measurement only). Record 2 r: worker r's read.cpp, READER_MARKS; record 2 r + 1: its
    write.cpp, WRITER_MARKS. A mark a kernel does not pass stays 0."""
    import torch
    import ttnn

    return ttnn.from_torch(torch.zeros(1, 1, 2 * SHARDS, 16, dtype=torch.int32), dtype=ttnn.uint32,
                           layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def run(x, history, taps, query, *, skip=None, entries=(), weight=None, eps=1e-6, out_dtype=None, normalized=False,
        unit=False, stamps=None):
    """x: the new row [1,1,1,D] float32. history: the convolution state [1,1,3,D], advanced in place.
    taps: Spans of 4 rows (tap for x, then for the three history rows). query: Spans of 1 row, scaled by 1/sqrt(D).
    skip: row added to the convolution (the residual stream), or None. entries: 0 to 4 normalized residual states.
    weight: Spans of the final norm's weight, with eps and out_dtype (bfloat16 or float32); None returns the mix m.
    normalized: also return n. unit: with the mix, also return u, its unit-RMS form with `eps`.
    stamps: a stamp_tensor, for the kernels built with clock records.
    Returns (res, n or None, h or m, u or None)."""
    return _launch([(x, history, skip, tuple(entries))], taps, query, weight=weight, eps=eps, out_dtype=out_dtype,
                   normalized=normalized, unit=unit, stamps=stamps)[0]


def most_rows(device):
    """Rows one program of run_many takes on this device: six workers each."""
    grid = device.compute_with_storage_grid_size()
    return grid.x * grid.y // SHARDS


def consecutive(histories):
    """Whether run_many takes rows with these histories: the rows of one history (one sequence) follow each other."""
    addresses = [h.buffer_address() for h in histories]
    runs = [a for i, a in enumerate(addresses) if not i or a != addresses[i - 1]]
    return len(runs) == len(set(runs))


def sequences(rows):
    """(first, end) of the runs of consecutive rows with the same history tensor: the rows of one sequence."""
    runs = []
    for i, row in enumerate(rows):
        if runs and row[1].buffer_address() == rows[runs[-1][0]][1].buffer_address():
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1])
    seen = set()
    for first, _ in runs:
        address = rows[first][1].buffer_address()
        if address in seen:
            raise ValueError("row_tail.run_many: the rows of a sequence (one history) must follow each other")
        seen.add(address)
    return [tuple(r) for r in runs]


def mirror_mask(bank, skip):
    """Bits select rows whose producers supplied a contiguous six-span mirror.

    Row zero stays readable in the existing format. Only accept identities
    tracked by the private decode bank. Recycled device addresses cannot match.
    """
    out = int(skip is not None and skip is getattr(bank, "_tail_skip", None))
    return out | (getattr(bank, "_tail_entries", 0) << 1)


def run_many(rows, taps, query, *, weight=None, eps=1e-6, out_dtype=None, normalized=False, unit=False, mirrors=None,
             router_panel=None):
    """run() for several rows at once: R rows on 6 R workers in one program, as many programs as the device takes
    (most_rows), in order. rows: per row (x, history, skip, entries) as run() takes them; skip None for every row
    or for none, the same number of entries for every row; taps, query, weight and the flags shared.

    Rows with the same history are rows of one sequence in order (consecutive): row j convolves with the rows
    before it, s0, s1, s2 = x_{j-1}, x_{j-2}, x_{j-3}, and the history's rows 0, 1, 2 behind them, as R one-row
    programs in order would; the history moves on by the sequence's rows (its last row writes [x_{R-1}, x_{R-2},
    x_{R-3}], once the sequence's other rows in its program have read the history). Every row's arithmetic is the
    one-row program's: the same values bit for bit. Returns run()'s tuple per row."""
    if not rows:
        return []
    rows = [(x, history, skip, tuple(entries)) for x, history, skip, entries in rows]
    if mirrors is not None and len(mirrors) != len(rows):
        raise ValueError("Expected a source mask per mirrored row")
    runs = sequences(rows)
    if any((skip is None) != (rows[0][2] is None) or len(entries) != len(rows[0][3]) for _, _, skip, entries in rows):
        raise ValueError("row_tail.run_many: every row with a residual or none, the same number of entries")
    most = most_rows(rows[0][0].device())
    if router_panel is not None:
        import ttnn
        from .request_expert_down import panel_memory
        if normalized:
            if (not 2 <= len(rows) <= min(16, most) or unit or weight is None or out_dtype != ttnn.bfloat16
                    or router_panel.device() != rows[0][0].device()
                    or tuple(router_panel.shape) != (1, 1, len(rows), WIDTH)
                    or router_panel.memory_config() != ttnn.L1_MEMORY_CONFIG
                    or router_panel.dtype != ttnn.bfloat16 or router_panel.layout != ttnn.TILE_LAYOUT):
                raise ValueError("Shared QKV output needs consecutive L1 BF16 rows")
        elif (not 2 <= len(rows) <= min(16, most) or unit or weight is None
                or out_dtype not in (None, ttnn.bfloat16)
                or router_panel.device() != rows[0][0].device() or tuple(router_panel.shape) != (1, 1, 32, WIDTH)
                or router_panel.dtype != ttnn.bfloat16 or router_panel.layout != ttnn.TILE_LAYOUT
                or router_panel.memory_config() != panel_memory("input", len(rows))):
            raise ValueError("Shared router output needs a single wave of weighted BF16 rows")
    chains = []                                   # per row: (sequence's first row, its index j in the sequence)
    for first, end in runs:
        chains.extend((first, j) for j in range(end - first))
    results = []
    for start in range(0, len(rows), most):
        part = range(start, min(start + most, len(rows)))
        results.extend(_launch([rows[i] for i in part], taps, query, weight=weight, eps=eps, out_dtype=out_dtype,
                               normalized=normalized, unit=unit,
                               mirrors=None if mirrors is None else [mirrors[i] for i in part], router_panel=router_panel,
                               chains=[_chain(rows, runs, chains, i, part) for i in part]))
    return results


def _chain(rows, runs, chains, i, part):
    """Row i's sources and history role within the program of rows `part` (a range; TAIL_SEQUENCE), or None for a
    row that is its sequence alone: (earlier [(tensor, byte offset)] * 3, whether it writes the history, how many
    groups of this program read the history before, the writer's group in this program to signal or None)."""
    first, j = chains[i]
    end = next(e for f, e in runs if f == first)
    if end - first == 1:
        return None
    history = rows[i][1]
    earlier = [(rows[i - k][0], 0) if j - k >= 0 else (history, 64 * (k - j - 1)) for k in (1, 2, 3)]
    last = end - 1
    reads = lambda r: chains[r][1] <= 2                                   # noqa: E731  s0..s2 reach the history
    writes = i == last
    readers = sum(1 for r in range(first, last) if r in part and reads(r)) if writes else 0
    # The writer's group in this program; a reader in an earlier program has finished before the writer starts.
    signals = last - part.start if (i != last and reads(i) and last in part) else None
    return earlier, writes, readers, signals


def _launch(jobs, taps, query, *, weight=None, eps=1e-6, out_dtype=None, normalized=False, unit=False, stamps=None,
            chains=None, mirrors=None, router_panel=None):
    """One program: per job (x, history, skip, entries) six workers. chains: per job _chain's tuple or None."""
    import ttnn
    from .worker_grid import row_major_workers

    x = jobs[0][0]
    device = x.device()
    entries_count = len(jobs[0][3])
    skipped = jobs[0][2] is not None
    sequence = chains is not None and any(c is not None for c in chains)
    for job_x, history, skip, entries in jobs:
        rows_in = [job_x, *([skip] if skip is not None else []), *entries]
        if not fits(x, *rows_in) or tuple(history.shape) != (1, 1, 3, WIDTH) or history.dtype != ttnn.float32:
            raise ValueError("row_tail: expected float32 tile-layout DRAM rows of width 2304 and a three-row history")
        if len(entries) > MAX_ENTRIES:
            raise ValueError("row_tail: at most four residual states")
    if taps.rows != 4 or query.rows != 1 or (weight is not None and weight.rows != 1):
        raise ValueError("row_tail: four tap rows, one query row, one weight row")
    constant = [taps.tensor, query.tensor, *(job[1] for job in jobs), *([weight.tensor] if weight is not None else [])]
    if any(list(ttnn.TensorAccessorArgs(t).get_compile_time_args()) != list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
           for t in constant):
        raise ValueError("row_tail: the history and the constant spans must be placed like the rows")
    final = weight is not None
    if final and unit:
        raise ValueError("row_tail: the unit form comes with the mix, not with the weighted norm")
    out_dtype = (out_dtype or ttnn.bfloat16) if final else ttnn.float32
    if out_dtype not in (ttnn.bfloat16, ttnn.float32):
        raise ValueError("row_tail: the output is bfloat16 or float32")
    grid = device.compute_with_storage_grid_size()
    if grid.x < SHARDS or SHARDS * len(jobs) > grid.x * grid.y:
        raise ValueError("row_tail: needs six workers in a row, six a row of the program")
    from .qkv_stage import append_reads
    staged = append_reads("expert_tail" if normalized else "attention_tail", SHARDS * len(jobs))
    coords, cores = (staged.coords, staged.cores) if staged else row_major_workers(grid.x, SHARDS * len(jobs), grouped=True)
    coords = list(coords)
    memory = x.memory_config()
    allocate = lambda dtype: ttnn.allocate_tensor_on_device(x.shape, dtype, ttnn.TILE_LAYOUT, device, memory)  # noqa: E731
    outputs = [(allocate(ttnn.float32), allocate(ttnn.float32) if normalized else None,
                allocate(out_dtype) if router_panel is None else router_panel,
                allocate(ttnn.float32) if unit else None) for _ in jobs]

    address = lambda t: 0 if t is None else t.buffer_address()  # noqa: E731
    access = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    physical = [device.worker_core_from_logical_core(core) for core in coords]
    moves, ranks = [], []
    archive = sequence and len(jobs)>4 and os.getenv("INKLING_VERIFY_EIGHT")=="1"
    for g, ((job_x, history, skip, entries), (res, norm, h, u)) in enumerate(zip(jobs, outputs)):
        states = [address(e) for e in entries] + [0] * (MAX_ENTRIES - len(entries))
        places = [v for core in physical[SHARDS * g:SHARDS * (g + 1)] for v in (core.x, core.y)]
        chain = chains[g] if sequence else None
        for rank in range(SHARDS):                                 # the list of layout.hpp's namespace arg
            core = coords[SHARDS * g + rank]
            args = [rank, address(job_x), address(history), address(taps.tensor), address(skip), address(query.tensor),
                    address(weight.tensor) if final else 0, address(res), address(norm), address(h), address(u),
                    *states, *places, address(stamps)]
            if sequence:
                if chain is None:
                    earlier, writes, readers, signals = [(history, 0), (history, 64), (history, 128)], True, 0, None
                else:
                    earlier, writes, readers, signals = chain
                writer = physical[SHARDS * signals + rank] if signals is not None else None
                args += [v for tensor, offset in earlier for v in (address(tensor), offset)]
                args += [int(writes), readers, int(writer is not None), *((writer.x, writer.y) if writer else (0, 0))]
            if mirrors is not None:
                # Absolute slot 39, after the optional convolution history fields.
                args += [0] * (39 - len(args)) + [mirrors[g]]
            if archive:
                # A private verification fits in one launch (six cores per row).
                lag = sum(int(address(t[1]) == address(history)) for t in jobs[g+1:])
                args += [0] * (40 - len(args)) + [lag if lag >= 4 else 0]
            if router_panel is not None:
                # The record slot can encode a logical row here. This path
                # is private to run_many, which has no clock output.
                assert stamps is None
                args[27] = g
            moves.append((core, args))
            ranks.append((core, [rank]))
    defines = ([("TAIL_SKIP", "1")] if skipped else []) + ([("TAIL_FINAL", "1")] if final else []) + \
              ([("TAIL_UNIT", "1")] if unit else []) + ([("TAIL_NORMALIZED", "1")] if normalized else []) + \
              ([("TAIL_BF16", "1")] if out_dtype == ttnn.bfloat16 else [])
    if exchange_scale(len(jobs), final, unit, stamps):
        defines.append(("TAIL_EXCHANGE", "1"))
    # The data-movement kernels only: clock records, piece requests with one state per DRAM bank, rows of a sequence.
    moving = defines + ([("TAIL_STAMPS", "1")] if stamps is not None else []) + \
        ([("TAIL_BANKED", "1")] if banked() else []) + ([("TAIL_SEQUENCE", "1")] if sequence else [])
    if os.getenv("INKLING_VERIFY_FOUR") == "1":
        moving.append(("EXTRA_LAG", "1"))
    if router_panel is not None:
        moving.append(("TAIL_QKV_PANEL" if normalized else "TAIL_ROUTER_PANEL", "1"))
    if archive:
        moving.append(("TAIL_ARCHIVE", "1"))
    if mirrors is not None:
        moving.append(("TAIL_MIRROR", "1"))
    constants = [SHARDS, entries_count, *access(x), *access(outputs[0][2]), *([] if stamps is None else access(stamps))]

    config = ttnn.ComputeConfigDescriptor()
    config.math_fidelity = ttnn.MathFidelity.HiFi4
    config.math_approx_mode = False
    config.fp32_dest_acc_en = True
    config.dst_full_sync_en = True                                # one Dest of 8 float32 tiles, never flipped
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for cb in (CB_IN, CB_RECV, CB_COEF):
        modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    config.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)

    def kernel(name, kernel_config, compile_time, runtime, options):
        return ttnn.KernelDescriptor(kernel_source=str(_KDIR / name), core_ranges=cores, config=kernel_config,
                                     compile_time_args=compile_time, runtime_args=runtime, defines=options)

    kernels = [kernel("read.cpp", ttnn.ReaderConfigDescriptor(), constants, moves, moving),
               kernel("write.cpp", ttnn.WriterConfigDescriptor(), constants, moves, moving),
               kernel("compute.cpp", config, [SHARDS, entries_count, f32_bits(1.0 / WIDTH), f32_bits(eps)], ranks, defines)]
    buffers = []
    for cb, pages, dtype in ((CB_IN, 8, ttnn.float32), (CB_STAT, 1, ttnn.float32), (CB_RECV, 1, ttnn.float32),
                             (CB_COEFOUT, 1, ttnn.float32), (CB_COEF, 1, ttnn.float32), (CB_RES, 1, ttnn.float32),
                             (CB_H, 1, out_dtype)):
        page = TILE // 2 if dtype == ttnn.bfloat16 else TILE
        fmt = ttnn.CBFormatDescriptor(buffer_index=cb, data_format=dtype, page_size=page)
        buffers.append(ttnn.CBDescriptor(total_size=pages * page, core_ranges=cores, format_descriptors=[fmt]))
    semaphores = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in range(5 if sequence else 3)]
    tensors = [taps.tensor, query.tensor, *([weight.tensor] if final else []), *([] if stamps is None else [stamps])]
    for (job_x, history, skip, entries), (res, norm, h, u) in zip(jobs, outputs):
        tensors += [job_x, history, *([skip] if skip is not None else []), *entries, res,
                    *([norm] if normalized else []), *([u] if unit else []), h]
    if staged:
        tensors[:0] = staged.tensors
        kernels.append(staged.kernel)
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers, semaphores=semaphores))  # h last
    return outputs
