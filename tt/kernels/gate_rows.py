# SPDX-License-Identifier: MIT
"""The message gates of a visit for several rows (requests, or rows of one sequence) and the norms behind them as
ONE device program: gate_group (tt/kernels/gate_group.py) with every operand row tile carrying up to 32 rows.
Original to this repository.

Per gate and row r, as gate_group computes it for one row:
    c_r   = [unit(h_r) | unit(m_r)] @ Wd                 4608 -> 64
    f, g  = c_r @ Wf, c_r @ Wm                           64 -> 2304
    y_r   = (h_r - tanh(f) h_r) + tanh(g) m_r
    out_r = bf16((y_r * rsqrt(mean(y_r^2) + eps)) * w)

The grouped decode step ran these for more than three rows as a controller program and a projection program for
up to 8 requests each and a norm program behind them (decode60 round 19: 9.0 ms of a 16-request step, 96 calls
each), and for up to three rows as gate_group programs, one per row's q, k and v gates. Here the gate's weights are
read once for all rows and the matrix products take the rows in the rows of their tiles, as they take one row:
36 workers a gate, the q, k and v gates of a visit one program of 108 workers, the MLP gate one of 36.

Arithmetic: every row gets the values gate_group gives that row alone. The matrix products keep rows apart; the
controller's 18 partials and the norm's 36 partial sums of every row are added on the SFPU in gate_group's order;
the blend is gate_group's whole-tile form (its ROW_SFPU form gives the same values), the output's scaling and
rounding its finish_vector with each row's inverse norm taken, as gate_group takes it, from column 0 (the lanes of a
row hold its sum added in other orders, which can differ in the last bit).

Workers: as gate_group (36 per gate, row-major). The partials of c travel as 256-byte blocks of four face rows, two
rows a block (a position); the norm sums as blocks of four rows (a band). Leaders keep their sums in pages the
workers read themselves (gate_group's PULL).
"""
import os
from pathlib import Path

from .gate_group import D, RANK, WORKERS, _accessor, _row, f32_bits, output_memory

_KDIR = Path(__file__).with_suffix("")
(CB_X, CB_WD, CB_PART, CB_RECV, CB_CL, CB_C, CB_WP, CB_FG, CB_HM, CB_Y, CB_NP, CB_RECVN, CB_INVL, CB_INV, CB_NW,
 CB_OUT) = range(16)
MAX_ROWS = 16


def wave_size():
    return 32 if os.getenv("INKLING_GATE_FULL_TILE") == "1" else MAX_ROWS


def control_rows(n, split):
    """Tile height for the first projection only. The second projection remains full height."""
    if split or os.getenv("INKLING_TINY_GATE") != "1" or not 2 <= n <= MAX_ROWS:
        return 0
    return 4 if n <= 4 else 8 if n <= 8 else 16


def fits(gates):
    """gates: per gate ((wd, wf, wm, norm_w), [(unit_h, unit_m, h, m) per row]). 1 to 3 gates of 1 to 32 rows each, the
    same number of rows for every gate; rows [1,1,1,2304] float32 tiles, Wd [4608, 64] and Wf, Wm [64, 2304] in
    bfloat16 or float32 tiles, interleaved; the same layouts throughout."""
    import ttnn
    if not 1 <= len(gates) <= 3:
        return False
    count = len(gates[0][1])
    if not 1 <= count <= wave_size() or any(len(rows) != count for _, rows in gates):
        return False
    if count > MAX_ROWS and any(t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                                  for _, group in gates for row in group for t in row[:2]):
        return False
    layouts = None
    for (wd, wf, wm, nw), rows in gates:
        if not _row(nw, ttnn.float32):
            return False
        if tuple(wd.shape) != (1, 1, 2 * D, RANK) or tuple(wf.shape) != (1, 1, RANK, D) or tuple(wm.shape) != (1, 1, RANK, D):
            return False
        if wd.dtype not in (ttnn.bfloat16, ttnn.float32) or wf.dtype not in (ttnn.bfloat16, ttnn.float32) or wm.dtype != wf.dtype:
            return False
        if any(t.layout != ttnn.TILE_LAYOUT for t in (wd, wf, wm)):
            return False
        for row in rows:
            if not all(_row(t, ttnn.float32) for t in row):
                return False
        mine = [_accessor(t) for t in (*rows[0], wd, wf, wm, nw)]
        if layouts is None:
            layouts = (mine, wd.dtype, wf.dtype)
        elif (mine, wd.dtype, wf.dtype) != layouts:
            return False
        if any([_accessor(t) for t in row] != mine[:4] for row in rows[1:]):
            return False
    device = gates[0][1][0][2].device()
    grid = device.compute_with_storage_grid_size()
    return WORKERS * len(gates) <= grid.x * grid.y


def _units(gates, l1, all_inputs):
    """Pack each distinct group of unit rows once, even if Q/K/V share it."""
    import ttnn
    from .worker_grid import row_major_workers
    rows = len(gates[0][1])
    dev = gates[0][1][0][0].device()
    src = {}
    for _, items in gates:
        for which in range(4 if all_inputs else 2):
            ts = [item[which] for item in items]
            src[tuple(t.buffer_address() for t in ts)] = ts
    targets = {addr: ttnn.allocate_tensor_on_device(
        ttnn.Shape((1, 1, rows, D)), ttnn.float32, ttnn.TILE_LAYOUT, dev,
        ttnn.L1_MEMORY_CONFIG if l1 else ttnn.DRAM_MEMORY_CONFIG) for addr in src}
    cols = D // 32
    jobs = cols * len(src)
    grid = dev.compute_with_storage_grid_size()
    n = min(jobs, grid.x * grid.y)
    _, cores = row_major_workers(grid.x, n, grouped=True)
    first = gates[0][1][0][0]
    x = next(iter(targets.values()))
    shared = [jobs, n, grid.x]
    tensors = []
    for addr, values in src.items():
        shared.extend([targets[addr].buffer_address(), *addr])
        tensors.extend(values)
    duplex = os.getenv("INKLING_GATE_DUPLEX") == "1"
    pages = (jobs + n - 1) // n
    batch = duplex and rows > MAX_ROWS and 1 < pages <= 4 and os.getenv("INKLING_GATE_GATHER_BATCH") == "1"
    defs = [("GATE_GATHER_BATCH", str(pages))] if batch else []
    kernels = []
    for side in range(2 if duplex else 1):
        cfg = ttnn.WriterConfigDescriptor() if side else ttnn.ReaderConfigDescriptor()
        kernels.append(ttnn.KernelDescriptor(kernel_source=str(_KDIR / "gather.cpp"), core_ranges=cores,
            compile_time_args=[rows, cols, *_accessor(first), *_accessor(x)], common_runtime_args=shared,
            config=cfg, defines=defs + [("GATE_GATHER_SIDE", str(side))] if duplex else []))
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=4096)
    cb = ttnn.CBDescriptor(core_ranges=cores, total_size=4096 * (pages if batch else 1), format_descriptors=[fmt])
    ttnn.generic_op([*tensors, *targets.values()], ttnn.ProgramDescriptor(kernels=kernels, cbs=[cb]))
    return targets


def run_router(gates, eps, panels):
    """Deliver the MLP gate output to the shared input of router and gate/up.

    Physical even rows hold logical rows 0..15 and odd rows hold 16..31.
    Wide jobs run in physical order and clear unused results. Up to 16
    jobs use the narrow writer to address the active even lanes only.
    """
    from .request_expert_down import panel_memory
    import ttnn
    params, rows = gates[0]
    n = len(rows)
    if len(gates) != 1 or not 2 <= n <= wave_size():
        raise ValueError("Router panels require a single gate wave")
    dst, = panels[0]
    if (len(panels) != 1 or tuple(dst.shape) != (1, 1, 32, D) or dst.dtype != ttnn.bfloat16
            or dst.layout != ttnn.TILE_LAYOUT or dst.device() != rows[0][0].device()
            or dst.memory_config() != panel_memory("input", n)):
        raise ValueError("Router gate needs one BF16 input panel on the same device")
    if n <= 16:
        # Keep the narrow launch and scatter its live output rows directly.
        return run(gates, eps, outputs=panels, router_rows=n)
    active = rows + [rows[0]] * (32 - n)
    physical = [row for pair in zip(active[:16], active[16:]) for row in pair]
    return run([(params, physical)], eps, outputs=panels, router_rows=n)


def run(gates, eps, outputs=None, *, stamps=None, packed=False, router_rows=0):
    """The normalized, weighted, bfloat16 output row of every gate and row (as `fits`): [gate][row]. outputs: optional
    tensors to write, in that shape. For packed output each gate instead
    targets successive matrices of at most 16 rows for the dense stream."""
    import ttnn
    from .rownorm import _vector_unpack_mode
    from .worker_grid import decode_workers

    first_rows = gates[0][1]
    device = first_rows[0][2].device()
    grid = device.compute_with_storage_grid_size()
    G, R = len(gates), len(first_rows)
    if packed:
        heights = [min(16, R-start) for start in range(0, R, 16)]
        if (outputs is None or len(outputs) != G or any(len(group) != len(heights) for group in outputs)
                or any(tuple(dst.shape) != (1, 1, n, D) or dst.dtype != ttnn.bfloat16
                       or dst.layout != ttnn.TILE_LAYOUT or dst.memory_config() != outputs[0][0].memory_config()
                       or dst.memory_config() not in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)
                       or dst.device() != device
                       for group in outputs for dst, n in zip(group, heights))
                or len({dst.buffer_address() for group in outputs for dst in group}) != G * len(heights)):
            raise ValueError("Each gate needs distinct 16-row BF16 projection panels and its final live tail")
    if outputs is None:
        outputs = [[ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, 1, D)), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                                   output_memory(row[2])) for row in rows] for _, rows in gates]
    from .qkv_stage import append_reads
    staged = append_reads("message", WORKERS * G)
    coords, cores = (staged.coords, staged.cores) if staged else decode_workers(grid.x, WORKERS * G)
    coords = list(coords)
    places = [device.worker_core_from_logical_core(c) for c in coords]

    (wd0, wf0, _, _), _ = gates[0]
    wd_bytes = 2048 if wd0.dtype == ttnn.bfloat16 else 4096
    wp_bytes = 2048 if wf0.dtype == ttnn.bfloat16 else 4096
    reader_ct = [wd_bytes, wp_bytes]
    for t in (*first_rows[0], *gates[0][0]):
        reader_ct += _accessor(t)
    stagger = os.getenv("INKLING_GATE_STAGGER") == "1"
    split = os.getenv("INKLING_GATE_SPLIT") == "1"
    form = os.getenv("INKLING_GATE_READ", "plain")
    if form == "0":
        form = "plain"
    tuned = os.getenv("INKLING_GATE_NARROW") == "1" and (G > 1 or R >= 3) and R <= 4 and not split
    if form == "auto" and tuned:
        form = "local"
    if form == "auto":
        form = "local" if not split and (G > 1 or R >= 4) else "plain"
    if R > MAX_ROWS:
        form, split = "local", False
    all_inputs = form == "localall"
    if form not in ("plain", "interleave", "state", "matrix", "local", "localall"):
        raise ValueError("Unknown gate read form")
    if split and form != "plain":
        raise ValueError("The split gate reader requires plain row addressing")
    if form in ("state", "matrix", "local", "localall") and any(
        t.memory_config() != ttnn.DRAM_MEMORY_CONFIG for _, group in gates for row in group for t in row[:4 if all_inputs else 2]
    ):
        form = "plain"
    message = os.getenv("INKLING_GATE_MESSAGE_IO", "0")
    if message == "auto":
        message = "parallel" if R >= 8 or tuned else "0"
    if message not in ("0", "state", "parallel"):
        raise ValueError("INKLING_GATE_MESSAGE_IO must be 0, auto, state or parallel")
    if split or all_inputs or any(t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                                  for _, group in gates for row in group for t in row[2:]):
        message = "0"
    parallel = message == "parallel"
    packs = _units(gates, form != "matrix", all_inputs) if form in ("matrix", "local", "localall") else {}
    if packs:
        reader_ct += _accessor(next(iter(packs.values())))
    reader_common = []
    writer_common = []
    for j, ((wd, wf, wm, nw), rows) in enumerate(gates):
        reader_common += [wd.buffer_address(), wf.buffer_address(), wm.buffer_address(), nw.buffer_address()]
        if R > MAX_ROWS:
            # Share the controller inputs to fit 3 gates in 210 common words.
            if not packs:
                raise ValueError("Wide gate tiles require packed units")
            reader_common += [packs[tuple(row[i].buffer_address() for row in rows)].buffer_address()
                              for i in (0, 1)]
            reader_common += [t.buffer_address() for row in rows for t in row[2:]]
        else:
            reader_common += [t.buffer_address() for row in rows for t in row]
        if packs and R <= MAX_ROWS:
            for which in range(4 if all_inputs else 2):
                key = tuple(row[which].buffer_address() for row in rows)
                reader_common[-4*R + which] = packs[key].buffer_address()
        physical = places[WORKERS * j:WORKERS * (j + 1)]
        if split or parallel:
            # Two physical coordinates per word leave room for message addresses.
            if any(max(p.x, p.y) >= 256 for p in physical):
                raise ValueError("Gate workers need 8-bit NoC coordinates")
            xy = [p.x | (p.y << 8) for p in physical]
            writer_common += [x | (y << 16) for x, y in zip(xy[::2], xy[1::2])]
        else:
            writer_common += [p.x | (p.y << 16) for p in physical]
        writer_common += [out.buffer_address() for out in outputs[j]]
        if split:
            writer_common += [t.buffer_address() for row in rows for t in row[:2]]
        if parallel:
            writer_common += [row[3].buffer_address() for row in rows]
    per_core = [(c, [i % WORKERS, i // WORKERS]) for i, c in enumerate(coords)]
    # One controller reduction per pair of rows, one inverse-norm reduction per four.
    # Every reducer consumes the same blocks in stripe order as the single-leader path.
    fan = R > MAX_ROWS or os.getenv("INKLING_GATE_REDUCERS") == "1"
    defines = [("GATE_ROWS", str(R)), ("GATE_FAN", "1" if fan else "0")]
    if os.getenv("INKLING_LIVE_SCALES") == "1":
        defines.append(("INKLING_BAND_SCALE", "1"))
    control = control_rows(R, split)
    if control:
        defines.append(("GATE_X_M", str(control)))
    blend = os.getenv("INKLING_GATE_BLEND", "0")
    if blend == "short":
        blend = "both" if R <= 4 else "0"
    if blend not in ("0", "live", "direct", "both"):
        raise ValueError("INKLING_GATE_BLEND takes 0, live, direct, both or short")
    if blend in ("live", "both") and R <= 4:
        defines.append(("GATE_LIVE_BLEND", "1"))
    if blend in ("direct", "both"):
        defines.append(("GATE_DIRECT_BLEND", "1"))
    if form != "plain":
        defines.append(("GATE_READ_" + ("MATRIX" if packs else form.upper()), "1"))
    if packs and all_inputs:
        defines.append(("GATE_READ_ALL", "1"))
    bcast = os.getenv("INKLING_GATE_BCAST")
    if R > MAX_ROWS or bcast == "1" or (bcast == "auto" and (R >= 4 or tuned)):
        defines.append(("GATE_BCAST", "1"))
    if stagger:
        defines.append(("GATE_STAGGER", "1"))
    if split:
        defines.append(("GATE_SPLIT", "1"))
    if message != "0":
        defines.append(("GATE_ROW_STATE", "1"))
    if parallel:
        defines.append(("GATE_WRITER_M", "1"))
    writer_defines = defines.copy()
    if router_rows:
        writer_defines.append(("GATE_ROUTER_ROWS", str(router_rows)))
    elif packed:
        writer_defines.append(("GATE_PANEL_OUTPUT", "1"))
    writer_ct = _accessor(outputs[0][0])
    if split:
        writer_ct += _accessor(first_rows[0][0]) + _accessor(first_rows[0][1])
    if parallel:
        writer_ct += _accessor(first_rows[0][3])
    writer_rt = per_core
    if stamps is not None:
        if (tuple(stamps.shape) != (G * WORKERS, 16) or stamps.dtype != ttnn.uint32
                or stamps.layout != ttnn.ROW_MAJOR_LAYOUT or stamps.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
            raise ValueError("Clock records need one 64-byte page per worker")
        writer_ct += _accessor(stamps)
        writer_defines.append(("GATE_CLOCK", "1"))
        writer_rt = [(c, [*args, stamps.buffer_address()]) for c, args in per_core]

    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi3                 # as gate_group
    cfg.fp32_dest_acc_en = True
    cfg.dst_full_sync_en = True
    cfg.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for cb in (CB_RECV, CB_FG, CB_HM, CB_Y, CB_RECVN, CB_INV, CB_NW):      # copied into Dest as float32
        modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)

    def cb(index, tiles, dtype, page):
        if index == CB_X and control:
            page = control * 32 * 4
            tile = ttnn._ttnn.program_descriptor.TileDescriptor(control, 32)
            fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page, tile=tile)
        else:
            fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)
        return ttnn.CBDescriptor(total_size=tiles * page, core_ranges=cores, format_descriptors=[fmt])

    F32, BF16 = 4096, 2048
    positions, bands = (R + 1) // 2, (R + 3) // 4
    if fan:
        positions = bands = 1
    wd_dtype, wp_dtype = wd0.dtype, wf0.dtype
    buffers = [cb(CB_X, 8, ttnn.float32, F32), cb(CB_WD, 8, wd_dtype, wd_bytes), cb(CB_PART, 1, ttnn.float32, F32),
               cb(CB_RECV, 2 * positions, ttnn.float32, F32), cb(CB_CL, positions, ttnn.float32, F32),
               cb(CB_C, 2, ttnn.float32, F32), cb(CB_WP, 8, wp_dtype, wp_bytes), cb(CB_FG, 4, ttnn.float32, F32),
               cb(CB_HM, 4, ttnn.float32, F32), cb(CB_Y, 2, ttnn.float32, F32), cb(CB_NP, 1, ttnn.float32, F32),
               cb(CB_RECVN, 3 * bands, ttnn.float32, F32), cb(CB_INVL, bands, ttnn.float32, F32),
               cb(CB_INV, 1, ttnn.float32, F32), cb(CB_NW, 2, ttnn.float32, F32), cb(CB_OUT, 2, ttnn.bfloat16, BF16)]
    if stamps is not None:
        buffers.append(cb(16, 1, ttnn.uint32, 64))
    kernels = [
        ttnn.KernelDescriptor(kernel_source=str(_KDIR / "read.cpp"), core_ranges=cores, compile_time_args=reader_ct,
                              runtime_args=per_core, common_runtime_args=reader_common,
                              config=ttnn.ReaderConfigDescriptor(), defines=defines),
        ttnn.KernelDescriptor(kernel_source=str(_KDIR / "write.cpp"), core_ranges=cores,
                              compile_time_args=writer_ct, runtime_args=writer_rt,
                              common_runtime_args=writer_common, config=ttnn.WriterConfigDescriptor(), defines=writer_defines),
        ttnn.KernelDescriptor(kernel_source=str(_KDIR / "compute.cpp"), core_ranges=cores,
                              compile_time_args=[f32_bits(1.0 / D), f32_bits(eps)],
                              runtime_args=[(c, [i % WORKERS]) for i, c in enumerate(coords)], config=cfg,
                              defines=defines),
    ]
    semaphores = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in range(5 if split or parallel else 4)]
    tensors = [t for shared, rows in gates for t in (*shared, *(v for row in rows for v in row))]
    tensors.extend(packs.values())
    if stamps is not None:
        tensors.append(stamps)
    if staged:
        tensors[:0] = staged.tensors
        kernels.append(staged.kernel)
    ttnn.generic_op([*tensors, *(out for outs in outputs for out in outs)],
                    ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers, semaphores=semaphores))
    return outputs


def enabled():
    """INKLING_GROUP_GATE_PROGRAM=1 (read per call): the grouped step's message gates of every row count from 2 on as
    gate_rows programs (layer.grouped_gate_rows)."""
    return os.getenv("INKLING_GROUP_GATE_PROGRAM") == "1"
