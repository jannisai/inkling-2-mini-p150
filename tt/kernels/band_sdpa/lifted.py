"""Evaluate row-dependent distance features directly in the final attention tile layout."""

import os
import torch
import ttnn
from ..worker_grid import row_major_workers
from .initial_plan import bands_for_prefix, split_projection
from pathlib import Path


def weights(device, projection, window=None):
    channels, extent = projection.shape
    assert channels == 16 and extent % 32 == 0
    c = torch.arange(extent + 128)
    lag = (c[None] // 32 - 1) * 32 + torch.arange(32)[:, None] - c[None] % 32
    valid = (lag >= 0) & (lag < extent) & (c[None] >= 32) & (c[None] < extent + 64)
    w = (projection[:, lag.clamp(0, extent - 1)].permute(1, 0, 2) * valid[:, None]).reshape(512, -1)
    if window is not None:
        tile = c // 32
        blocked = (
            ((tile[None] >= 1) & (tile[None] <= extent // 32 + 1) & (lag < 0))
            | (tile == extent // 32 + 3)
            | ((tile == 0) & (c % 32 != 0))
        )
        if window:
            blocked |= ((tile[None] >= 1) & (tile[None] <= extent // 32 + 1) & (lag >= window)) | (
                tile == extent // 32 + 2
            )
        w = torch.cat((w, blocked.float() * -1e20), dim=0)
    # The model stores the 16 x 1024 distance projection in BF16. Only
    # the negative mask sentinel is synthesized when lifting to 544 rows.
    # Leave higher-precision tables on the original path.
    form = os.getenv("INKLING_LIFT_BF16", "0")
    if form in ("1", "both") and torch.equal(projection,projection.bfloat16().float()):
        compact=ttnn.from_torch(w.bfloat16().contiguous(),dtype=ttnn.bfloat16,device=device,layout=ttnn.TILE_LAYOUT)
        if form=="1":
            return compact
        wide=ttnn.from_torch(w.contiguous(),dtype=ttnn.float32,device=device,layout=ttnn.TILE_LAYOUT)
        return wide,compact
    return ttnn.from_torch(w.contiguous(), dtype=ttnn.float32, device=device, layout=ttnn.TILE_LAYOUT)


def project(x, w, sinks, window, strip=6, fold=1, *, initial=False, local=False, first_head=0, num_heads=None, out=None, source_range=None):
    if isinstance(w,tuple):
        w=w[int(os.getenv("INKLING_LIFT_BF16")=="1")]
    total_heads, n, _ = x.shape
    origin, gap = 0, 0
    if source_range is not None:
        from .initial_plan import parent_tiles

        if tuple(sinks.shape) != (n, total_heads):
            raise ValueError("The sink must cover the full attention parent")
        origin, gap = parent_tiles(*source_range, n)
        n = source_range[1]
    heads = total_heads if num_heads is None else num_heads
    if not 0 <= first_head < first_head + heads <= total_heads:
        raise ValueError("Invalid distance band head range")
    cols = w.shape[-1] // 32
    jobs = heads * n // 32
    dev = x.device()
    grid = dev.compute_with_storage_grid_size()
    biased = w.shape[-2] == 544
    # On the measured 4K ranges, split the global band in halves as
    # well. Stagger the transfers on the two networks and fetch only
    # the face holding the live sink channel for each half.
    stripes = (biased and n == 4096 and total_heads == 24 and cols == 36 and strip == 6
               and w.dtype == ttnn.bfloat16 and (grid.x, grid.y) == (11, 10)
               and os.getenv("INKLING_LIFT_STRIPES") == "1"
               and os.getenv("INKLING_PROMPT_LINKS") == "2"
               and os.getenv("INKLING_LIFT_HALVES") == "1")
    # A lane owns the same 16 query positions in consecutive tiles.
    # It loads eight lag tiles plus the mask instead of all seventeen.
    # The two lanes write disjoint 1 KiB face pairs in the final tile.
    if (biased and fold == 1 and cols == 36 and strip == 6 and total_heads == 24
            and w.dtype == ttnn.bfloat16 and (grid.x, grid.y) == (11, 10)
            and (stripes or split_projection(n, local))
            and os.getenv("INKLING_LIFT_HALVES") == "1"):
        fold = 2
    if fold not in (1, 2, 4, 8, 16) or n % (32*fold) or grid.x * grid.y < fold*(cols // strip):
        raise ValueError("Need complete groups of query tiles and one worker per shift range")
    dma = int(os.getenv("INKLING_LIFT_DMA", "0"))
    if fold > 1 and dma:
        dma = 2
    bands = cols // strip
    assert cols % strip == 0 and strip in (2, 4, 6)
    jobs //= fold
    lines = min(jobs, grid.x * grid.y // (bands * fold))
    shape = (1, heads, n, 32 * cols)
    if out is None:
        out = ttnn.allocate_tensor_on_device(
            shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG if local else ttnn.DRAM_MEMORY_CONFIG
        )
    elif tuple(out.shape) != shape or out.dtype != ttnn.bfloat16:
        raise ValueError("Mismatched distance band destination")
    prune = initial and (biased or fold == 1) and os.getenv("INKLING_LIFT_TRIANGLE") == "1"
    plan = list(bands_for_prefix(n//32, heads, cols, strip, grid.x*grid.y//fold, fold)) if prune else None
    coords, cores = row_major_workers(grid.x, fold*(len(plan) if plan else lines * bands))
    rs = []
    cs = []
    ws = []
    for i, c in enumerate(coords):
        rank, phase = divmod(i, fold)
        line, band = divmod(rank, bands)
        a = line * jobs // lines
        b = (line + 1) * jobs // lines
        col = band * strip
        meta = []
        if plan:
            col, skip, a, b = plan[rank]
            meta = [skip, n//32//fold-skip]
        rs.append((c, [x.buffer_address(), w.buffer_address(), a, b, col, *meta, first_head*(n//32+gap)+origin, phase]))
        cs.append((c, [b - a]))
        ws.append((c, [out.buffer_address(), sinks.buffer_address(), a, b, col, *meta, first_head, phase, origin]))

    def acc(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    from ..worker_grid import prompt_kernels

    def kd(name, cfg, ct, rt):
        return prompt_kernels(n, "band" if stripes else None,
            kernel_source=str(Path(__file__).parent / name),
            config=cfg,
            core_ranges=cores,
            defines=[("INK_LIFT_TRIANGLE",str(int(prune))), ("INK_FOLD", str(fold)), ("INK_LIFT_BIAS", str(int(biased))),
                     ("INK_LIFT_DMA", str(dma)), ("INK_LIFT_GAP", str(gap)),
                     ("INK_LIFT_ROWS", str(n//32)), ("INK_LIFT_LANE", str(int(stripes)))],
            compile_time_args=ct,
            runtime_args=rt,
        )

    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi3,
        fp32_dest_acc_en=True,
        dst_full_sync_en=strip > 4,
        math_approx_mode=False,
    )
    k = [
        *kd("lift_read.cpp", ttnn.ReaderConfigDescriptor(), [strip, cols, *acc(x), *acc(w)], rs),
        *kd("lift_math.cpp", cfg, [strip], cs),
        *kd(
            "lift_write.cpp",
            ttnn.WriterConfigDescriptor(),
            [strip, cols, n // 32, total_heads, window, *acc(out), *acc(sinks)],
            ws,
        ),
    ]
    cb = []
    for index, pages, dt, size in (
        (0, 2 * (16 // fold + int(biased)), ttnn.float32, 4096),
        (1, (16 // fold + int(biased)) * strip, w.dtype, 2048 if w.dtype==ttnn.bfloat16 else 4096),
        (2, 2 * strip, ttnn.bfloat16, 2048),
        (3, fold, ttnn.float32, 4096),
        (4, 1, ttnn.float32, 4096),
    ):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dt, page_size=size)
        cb.append(ttnn.CBDescriptor(total_size=pages * size, core_ranges=cores, format_descriptors=[fmt]))
    ttnn.generic_op([x, w, sinks, out], ttnn.ProgramDescriptor(kernels=k, cbs=cb))
    return out
