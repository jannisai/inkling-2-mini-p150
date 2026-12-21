# SPDX-License-Identifier: MIT
"""Convolve a group of verification rows without reloading each candidate's history.

The static call sits after a projection with a residual. Full-attention K/V
instead have four additional coefficients per head, computed at every step.
Both paths keep three live FP32 lags and five rollback rows in the same
backing tile. Each worker owns disjoint channels through the entire span.
"""

import os
from pathlib import Path
import struct


def plan(count, depth, workers, *, dynamic):
    """Return workers per history and column stride, or None for the ordered fallback."""
    if count < 2 or count > (32 if dynamic else 16) or not (2 if dynamic else 1) <= depth <= 8 or count % depth:
        return None
    available = workers // (count // depth)
    if dynamic:
        # A head covers four 32-channel columns. Teams can split a head
        # into two or own whole heads. Never start in the middle of a tap.
        team = next((w for w in (16, 8, 4) if w <= available), 0)
    else:
        team = min(36, available)
    if not team:
        return None
    # A pair of SFPU loads selects alternating lanes of four consecutive
    # face rows. Start every operand at an even 32-channel offset.
    pairs = 16 if dynamic else 36
    stride = 2 * ((pairs + team - 1) // team)
    slots = (7 + depth) * stride + 8 * max(1, stride // 4) * depth if dynamic else (7 + 2 * depth) * stride
    if stride > (8 if dynamic else 12) or depth * stride > 16 or slots > 128:
        return None
    return team, stride, (slots + 31) // 32


def ordered_groups(owners):
    """Group equal-length sequences by identity and keep original positions for the writes."""
    indices = {}
    for i, owner in enumerate(owners):
        indices.setdefault(id(owner), []).append(i)
    if len({len(group) for group in indices.values()}) != 1:
        return None
    return list(indices.values())


def _full_history():
    return os.getenv("INKLING_VERIFY_FOUR") == os.getenv("INKLING_VERIFY_EIGHT") == "1"


def post(ops, rows, residuals):
    """Try an entire static residual span. No history is changed when we decline."""
    import ttnn

    if (
        not _full_history()
        or residuals is None
        or len(rows) < 2
        or len(ops) != len(rows)
        or len(rows) != len(residuals)
    ):
        return None
    groups = ordered_groups(ops)
    if not groups:
        return None
    depth = len(groups[0])
    device = rows[0].device()
    grid = device.compute_with_storage_grid_size()
    geometry = plan(len(rows), depth, grid.x * grid.y, dynamic=False)
    if geometry is None:
        return None
    # Two different Python objects can share a device history. Never
    # launch two teams that both believe they own its writes.
    taps = [(ops[g[0]].state, ops[g[0]].w_cur_s, ops[g[0]].w_state_s) for g in groups]
    if len({h.buffer_address() for h, _, _ in taps}) != len(groups):
        return None
    xs = [x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32) for x in rows]
    inputs = [*xs, *residuals, *(x for triple in taps for x in triple)]
    shape = (1, 1, 1, 2304)
    past = (1, 1, 3, 2304)
    if (
        any(tuple(t.shape) != shape for t in [*xs, *residuals])
        or any((tuple(h.shape), tuple(w.shape), tuple(v.shape)) != (past, shape, past) for h, w, v in taps)
        or any(
            t.device() != device
            or t.dtype != ttnn.float32
            or t.layout != ttnn.TILE_LAYOUT
            or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or tuple(t.padded_shape) != (1, 1, 32, 2304)
            for t in inputs
        )
    ):
        return None
    args = [3 + 2 * depth]
    for group, triple in zip(groups, taps, strict=True):
        args.extend(t.buffer_address() for t in triple)
        for tensors in (xs, residuals):
            args.extend(tensors[i].buffer_address() for i in group)
    return _launch(geometry, inputs, groups, args, (xs[0],), scale=None)


def heads(items, scale, depth):
    """Grouped full-attention K/V inputs in history order. The spans must be disjoint."""
    import ttnn

    if not items or not _full_history() or scale is None:
        return None
    x0, h0, _, d0 = items[0]
    device = x0.device()
    grid = device.compute_with_storage_grid_size()
    geometry = plan(len(items), depth, grid.x * grid.y, dynamic=True)
    if geometry is None:
        return None
    inputs = [t for row in items for t in row]
    if any(
        t.device() != device
        or t.dtype != ttnn.float32
        or t.layout != ttnn.TILE_LAYOUT
        or t.memory_config() not in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)
        for t in inputs
    ):
        return None
    shape = (1, 1, 1, 1024)
    padded = (1, 1, 32, 1024)
    groups = [range(i, i + depth) for i in range(0, len(items), depth)]
    if len({items[g.start][1].buffer_address() for g in groups}) != len(groups) or tuple(
        x0.padded_shape
    ) not in (shape, padded):
        return None
    args = [2 + 2 * depth]
    for group in groups:
        _, hist, coeff, _ = items[group.start]
        args.extend((hist.buffer_address(), coeff.buffer_address()))
        for i in group:
            x, h, w, d = items[i]
            if (
                tuple(x.shape) != shape
                or tuple(x.padded_shape) != tuple(x0.padded_shape)
                or x.memory_config() != x0.memory_config()
                or tuple(h.shape) != (1, 1, 3, 1024)
                or tuple(w.shape) != (1, 1, 4, 1024)
                or tuple(h.padded_shape) != padded
                or tuple(w.padded_shape) != padded
                or w.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                or h.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                or h.buffer_address() != hist.buffer_address()
                or w.buffer_address() != coeff.buffer_address()
                or tuple(d.shape) != (1, 1, 1, 32)
                or tuple(d.padded_shape) != (1, 1, 32, 32)
                or d.memory_config() != d0.memory_config()
            ):
                return None
            args.extend((x.buffer_address(), d.buffer_address()))
    return _launch(geometry, inputs, groups, args, (h0, x0, d0), scale=scale)


def _launch(geometry, inputs, groups, args, accessors, *, scale):
    import ttnn
    from .worker_grid import row_major_workers
    from .headrows import NUM_CBS
    from .rownorm import _vector_unpack_mode

    dynamic = scale is not None
    width = 1024 if dynamic else 2304
    depth = len(groups[0])
    count = depth * len(groups)
    team, stride, pages = geometry
    device = inputs[0].device()
    grid = device.compute_with_storage_grid_size()
    if dynamic and os.getenv("INKLING_QKV_ROW_TILES") == "1":
        # The only consumer is headrows.normalize_rows, which understands
        # both 128-byte L1 pages and conventional 4096-byte DRAM pages.
        from .dense_stream import projection_rows

        outs = projection_rows(device, count, width)
    else:
        shape = ttnn.Shape((1, 1, 1, width))
        outs = [
            ttnn.allocate_tensor_on_device(
                shape, ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
            )
            for _ in range(count)
        ]
    common = [width // 32, team, grid.x]
    read = [*common, *args]
    write = [*common, depth, *(outs[i].buffer_address() for group in groups for i in group)]
    _, cores = row_major_workers(grid.x, team * len(groups), grouped=True)
    config = ttnn.ComputeConfigDescriptor()
    config.fp32_dest_acc_en = True
    config.dst_full_sync_en = True
    config.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
    modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    config.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)
    defines = [("INK_CONV_REQUESTS", "1")]
    if dynamic:
        defines.append(("INK_DYNAMIC_CONV", "1"))
    src = Path(__file__).with_suffix("")

    def access(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    def kernel(name, cfg, addresses, params):
        return ttnn.KernelDescriptor(
            kernel_source=str(src / name),
            core_ranges=cores,
            config=cfg,
            compile_time_args=[stride, depth, *params],
            runtime_args=[],
            common_runtime_args=addresses,
            defines=defines,
        )

    math_args = [struct.unpack("<I", struct.pack("<f", scale))[0]] if dynamic else []
    kernels = [
        kernel("read.cpp", ttnn.ReaderConfigDescriptor(), read, [a for t in accessors for a in access(t)]),
        kernel("compute.cpp", config, [], math_args),
        kernel("write.cpp", ttnn.WriterConfigDescriptor(), write, access(outs[0])),
    ]
    buffers = []
    for index, tiles in ((0, pages), (1, 3), (2, 1)):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=4096)
        buffers.append(ttnn.CBDescriptor(total_size=tiles * 4096, core_ranges=cores, format_descriptors=[fmt]))
    ttnn.generic_op([*inputs, *outs], ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers))
    return outs
