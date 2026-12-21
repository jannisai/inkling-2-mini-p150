# SPDX-License-Identifier: MIT
"""The message gates of a decode visit and the norms behind them as ONE device program. Original to this
repository.

Per gate (MessageGate, then the RMSNorm that takes its output; tt/message_gate.py, tt/layer.py):
    c   = [unit(h) | unit(m)] @ Wd                   4608 -> 64, unit(x) = x / rms(x) (the caller has them)
    f   = c @ Wf,  g = c @ Wm                        64 -> 2304
    y   = (h - tanh(f) h) + tanh(g) m                in message_project's order
    out = bf16((y * rsqrt(mean(y^2) + eps)) * w)     in rownorm's order, rounded to nearest even
INKLING_GATE_ROWS=1 (read per call): the blend and the output's scaling and rounding on row 0 only (compute.cpp,
ROW_SFPU); the same values. INKLING_GATE_MCAST=1: the two broadcasts (c from its two leaders, the inverse norm from
worker 0) as NoC multicasts to the rows of the gate's workers instead of 36 or 72 writes and 36 semaphore increments
each (write.cpp, MCAST); the same values. INKLING_GATE_PULL=1 (not with MCAST): the broadcasts send only the
semaphore increments, and every worker reads c and the inverse norm from the leaders' buffers itself (write.cpp,
PULL); the same values. This replaces, per gate group, the controller program (controller_triplet, or rowproj for one gate), the
projection program (message_project) and the norm program (rownorm) behind it. The q, k and v gates of a visit are
one group (three gates, 108 workers); the MLP gate is a group of one.

Arithmetic: the controller and the projections are matrix products as before (float32 operands, HiFi3, float32
accumulation; the weights may be bfloat16 copies holding the same values, which give the same products); the
blend and the norm are the same SFPU operations. What differs is the order of float32 additions: the controller
adds 18 partials of 256 inputs (before: 36 of 128), the norm adds 36 partial sums of 64 squares (before: one
worker over the whole row).

Workers: 36 per gate, row-major on the device grid. Worker w of a gate
  controller  stripe s = w % 18 of the 4608 inputs (tiles 8s .. 8s+7 of [unit(h) | unit(m)]) for N-tile n = w // 18
              of c; its partial goes to worker 18 n as a 256-byte block
  leaders     workers 0 and 18 add their 18 blocks on the SFPU (float32, in stripe order) and send c's 32 values
              to every worker of the gate
  projection  output tiles 2w, 2w+1: f, g, the blend; the sum of its 64 squares goes to worker 0
  norm        worker 0 adds the 36 sums, computes rsqrt(sum * (1/2304) + eps) and sends it to every worker; each
              scales, weights, rounds and writes its 64 values of row 0 of the output
"""
import os
import struct
from pathlib import Path

_KDIR = Path(__file__).with_suffix("")
(CB_X, CB_WD, CB_PART, CB_RECV, CB_CL, CB_C, CB_WP, CB_FG, CB_HM, CB_Y, CB_NP, CB_RECVN, CB_INVL, CB_INV, CB_NW,
 CB_OUT) = range(16)
D, RANK, WORKERS = 2304, 64, 36


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _accessor(t):
    import ttnn
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _row(t, dtype=None):
    import ttnn
    return (tuple(t.shape) == (1, 1, 1, D) and t.layout == ttnn.TILE_LAYOUT
            and (dtype is None or t.dtype == dtype)
            and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED)


def fits(gates):
    """gates: per gate (unit_h, unit_m, h, m, wd, wf, wm, norm_w). Rows [1,1,1,2304] float32 tiles, Wd [4608, 64]
    and Wf, Wm [64, 2304] in bfloat16 or float32 tiles, interleaved; the same layouts for every gate."""
    import ttnn
    if not 1 <= len(gates) <= 3:
        return False
    for uh, um, h, m, wd, wf, wm, nw in gates:
        if not all(_row(t, ttnn.float32) for t in (uh, um, h, m, nw)):
            return False
        if tuple(wd.shape) != (1, 1, 2 * D, RANK) or tuple(wf.shape) != (1, 1, RANK, D) or tuple(wm.shape) != (1, 1, RANK, D):
            return False
        if wd.dtype not in (ttnn.bfloat16, ttnn.float32) or wf.dtype not in (ttnn.bfloat16, ttnn.float32) or wm.dtype != wf.dtype:
            return False
        if any(t.layout != ttnn.TILE_LAYOUT for t in (wd, wf, wm)):
            return False
    first = [_accessor(t) for t in gates[0]]
    if any([_accessor(t) for t in gate] != first for gate in gates[1:]):
        return False
    if any(gate[4].dtype != gates[0][4].dtype or gate[5].dtype != gates[0][5].dtype for gate in gates[1:]):
        return False
    device = gates[0][2].device()
    grid = device.compute_with_storage_grid_size()
    return WORKERS * len(gates) <= grid.x * grid.y


def rectangles(device, coords, most=None):
    """The workers of one gate (logical cores, row-major) as NoC multicast rectangles: one per run of a grid row
    whose NoC x coordinates follow each other (a row splits where they jump), of at most `most` cores
    (INKLING_GATE_MCAST_CORES; the simulator check takes single cores: its NoC model rejects multicast rectangles in
    these coordinates). Returns ([(start x | y << 16, end x | y << 16, cores)], the rectangle of every worker)."""
    most = most or int(os.getenv("INKLING_GATE_MCAST_CORES", "0") or 0) or len(coords)
    places = [device.worker_core_from_logical_core(c) for c in coords]
    rects, mine = [], []
    for i, (c, p) in enumerate(zip(coords, places)):
        if (i and c.y == coords[i - 1].y and p.y == places[i - 1].y and p.x == places[i - 1].x + 1
                and rects[-1][2] < most):
            start, _, count = rects[-1]
            rects[-1] = (start, p.x | (p.y << 16), count + 1)
        else:
            rects.append((p.x | (p.y << 16), p.x | (p.y << 16), 1))
        mine.append(len(rects) - 1)
    return rects, mine


def output_memory(h):
    """Where the norm program would have put its bfloat16 output (rownorm.output_memory)."""
    import ttnn
    from .rownorm import output_memory as norm_output
    return norm_output(h, ttnn.bfloat16, weighted=True)


def run(gates, eps, outputs=None):
    """The normalized, weighted, bfloat16 output row of every gate (as `fits`). outputs: optional tensors to write."""
    import ttnn
    from .rownorm import _vector_unpack_mode
    from .worker_grid import decode_workers

    device = gates[0][2].device()
    grid = device.compute_with_storage_grid_size()
    G = len(gates)
    if outputs is None:
        outputs = [ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, 1, D)), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                                  output_memory(gate[2])) for gate in gates]
    coords, cores = decode_workers(grid.x, WORKERS * G)
    coords = list(coords)
    places = [device.worker_core_from_logical_core(c) for c in coords]

    wd_bytes = 2048 if gates[0][4].dtype == ttnn.bfloat16 else 4096
    wp_bytes = 2048 if gates[0][5].dtype == ttnn.bfloat16 else 4096
    reader_ct = [wd_bytes, wp_bytes]
    for t in gates[0]:
        reader_ct += _accessor(t)
    reader_common = [t.buffer_address() for gate in gates for t in gate]
    mcast = os.getenv("INKLING_GATE_MCAST") == "1"
    # INKLING_GATE_PULL=1 (read per call, not with MCAST): the broadcasts as semaphore increments only; each worker
    # reads c and the inverse norm from the leaders' buffers itself (write.cpp, PULL). The same values.
    pull = not mcast and os.getenv("INKLING_GATE_PULL") == "1"
    writer_common, own, writer_ct = [], [], _accessor(outputs[0])
    if mcast:
        plans = [rectangles(device, coords[WORKERS * j:WORKERS * (j + 1)]) for j in range(G)]
        most = max(len(rects) for rects, _ in plans)
        writer_ct = writer_ct + [most]
    for j, out in enumerate(outputs):
        mine_places = places[WORKERS * j:WORKERS * (j + 1)]
        writer_common.append(out.buffer_address())
        if not mcast:
            writer_common += [p.x | (p.y << 16) for p in mine_places]
            continue
        rects, mine = plans[j]
        writer_common += [mine_places[0].x | (mine_places[0].y << 16), mine_places[18].x | (mine_places[18].y << 16),
                          len(rects)]
        for start, end, cores_in in rects + [(0, 0, 0)] * (most - len(rects)):
            writer_common += [start, end, cores_in]
        own += mine
    per_core = [(c, [i % WORKERS, i // WORKERS]) for i, c in enumerate(coords)]
    writer_per_core = [(c, [i % WORKERS, i // WORKERS, own[i]]) for i, c in enumerate(coords)] if mcast else per_core

    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi3                 # as the controller and projection programs
    cfg.fp32_dest_acc_en = True
    cfg.dst_full_sync_en = True
    cfg.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for cb in (CB_RECV, CB_FG, CB_HM, CB_Y, CB_RECVN, CB_INV, CB_NW):      # copied into Dest as float32
        modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)

    def cb(index, tiles, dtype, page):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)
        return ttnn.CBDescriptor(total_size=tiles * page, core_ranges=cores, format_descriptors=[fmt])

    F32, BF16 = 4096, 2048
    wd_dtype, wp_dtype = gates[0][4].dtype, gates[0][5].dtype
    buffers = [cb(CB_X, 8, ttnn.float32, F32), cb(CB_WD, 8, wd_dtype, wd_bytes), cb(CB_PART, 1, ttnn.float32, F32),
               cb(CB_RECV, 2, ttnn.float32, F32), cb(CB_CL, 1, ttnn.float32, F32), cb(CB_C, 2, ttnn.float32, F32),
               cb(CB_WP, 8, wp_dtype, wp_bytes), cb(CB_FG, 4, ttnn.float32, F32), cb(CB_HM, 4, ttnn.float32, F32),
               cb(CB_Y, 2, ttnn.float32, F32), cb(CB_NP, 1, ttnn.float32, F32), cb(CB_RECVN, 3, ttnn.float32, F32),
               cb(CB_INVL, 1, ttnn.float32, F32), cb(CB_INV, 1, ttnn.float32, F32), cb(CB_NW, 2, ttnn.float32, F32),
               cb(CB_OUT, 2, ttnn.bfloat16, BF16)]
    kernels = [
        ttnn.KernelDescriptor(kernel_source=str(_KDIR / "read.cpp"), core_ranges=cores, compile_time_args=reader_ct,
                              runtime_args=per_core, common_runtime_args=reader_common,
                              config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(_KDIR / "write.cpp"), core_ranges=cores,
                              compile_time_args=writer_ct, runtime_args=writer_per_core,
                              common_runtime_args=writer_common, config=ttnn.WriterConfigDescriptor(),
                              defines=[("MCAST", "1")] if mcast else [("PULL", "1")] if pull else []),
        ttnn.KernelDescriptor(kernel_source=str(_KDIR / "compute.cpp"), core_ranges=cores,
                              compile_time_args=[f32_bits(1.0 / D), f32_bits(eps)],
                              runtime_args=[(c, [i % WORKERS]) for i, c in enumerate(coords)], config=cfg,
                              defines=[("ROW_SFPU", "1")] if os.getenv("INKLING_GATE_ROWS") == "1" else []),
    ]
    semaphores = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in range(6 if mcast else 4)]
    tensors = [t for gate in gates for t in gate]
    ttnn.generic_op([*tensors, *outputs], ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers, semaphores=semaphores))
    return outputs


def reference(unit_h, unit_m, h, m, wd, wf, wm, w, eps):
    """float64 definition on host tensors (rows [2304], wd [4608, 64], wf/wm [64, 2304], w [2304]); the result
    before the bfloat16 rounding."""
    import torch
    c = torch.cat([unit_h.double(), unit_m.double()]) @ wd.double()
    f, g = c @ wf.double(), c @ wm.double()
    y = (h.double() - torch.tanh(f) * h.double()) + torch.tanh(g) * m.double()
    return y * torch.rsqrt((y * y).mean() + eps) * w.double()
