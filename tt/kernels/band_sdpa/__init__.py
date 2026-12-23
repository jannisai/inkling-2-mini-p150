"""Banded learned-position attention for a bounded chunk of Inkling prefill."""

import os
from pathlib import Path
import torch
import ttnn

from .initial_plan import continuation_query, local_kv_chunk, local_sliding_range, sliding_band_heads
from ..flat_heads import normalized
from ..prefill_gate import attn_output
from ..prefill_relative import sdpa_mask
from ...long_context import cached_heads


def attention(attn, xq, xk, xv, bundle, rows, cache_heads_first):
    from ...attention import HeadMajorKV
    from .native import ink_cut

    cfg = attn.config
    size = xq.shape[-2]
    heads, kv, dim = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
    offset = getattr(rows, "start", 0)
    window = cfg.sliding_window if cfg.is_sliding else 0
    begin = max(0, offset - window) if window else 0
    history = offset - begin
    fused_query_scale = os.getenv("INKLING_PACK_Q") == "1" and (window or offset + size <= cfg.log_scaling_n_floor)
    q = normalized(bundle, attn.weights.q_scale, heads, dim, cfg.qk_l2_clip_threshold,
                   attn._qb.tile("q"), bf16_gain=cfg.scaling if fused_query_scale else None)
    # Sliding attention and its BF16 cache use the same rounding of the
    # normalized head. Preserve the FP32 source of every block-float cache.
    pack_kv = bool(window and os.getenv("INKLING_PACK_KV") == "1" and
                   all(t.dtype == ttnn.bfloat16 for t in attn.kv_cache))
    k, v = attn._kv(xk, xv, decode=False, n_real=rows, heads_first=True, bf16=pack_kv)
    gain = None
    if not window and offset + size > cfg.log_scaling_n_floor:
        # All global visits with the same scaling law use the same positions.
        # A chunk owns this small tensor. Its lifetime never spans other requests.
        gains = getattr(rows, "band_position_gains", None)
        if gains is None:
            gains = {}
            if hasattr(rows, "__dict__"):
                rows.band_position_gains = gains
        key = (offset, size, cfg.log_scaling_n_floor, cfg.log_scaling_alpha)
        if key not in gains:
            positions = torch.arange(offset+1, offset+size+1, dtype=torch.float32)
            tau = 1 + cfg.log_scaling_alpha * torch.log((positions / cfg.log_scaling_n_floor).clamp_min(1))
            gains[key] = ttnn.from_torch(tau.reshape(1, size, 1), device=xq.device(),
                                        layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32)
        gain = gains[key]
        # The normalized FP32 query is a private allocation. The gain
        # broadcasts over heads and columns, while each query entry is
        # read once. Reuse its tiles before the BF16 conversion.
        if size == 8192 and os.getenv("INKLING_REUSE_SCALE_ROWS") == "1":
            q = ttnn.mul(q, gain, output_tensor=q)
        else:
            q = ttnn.mul(q, gain)
    q = ttnn.unsqueeze(q if fused_query_scale else ttnn.mul(q, cfg.scaling, dtype=ttnn.bfloat16), 0)
    tile = 128 if size % 128 == 0 and history % 128 == 0 else 32
    sink = ttnn.reshape(attn._seg(bundle, "sink"), (size, heads))
    if sink.dtype == ttnn.bfloat16:
        sink = ttnn.typecast(sink, ttnn.float32)
    features = None
    if attn.weights.prefill_lifted_weights is not None:
        features = normalized(
            bundle, attn.weights.rel_scale, heads, cfg.d_rel, cfg.rel_l2_clip_threshold, attn._qb.tile("rel")
        )
        if gain is not None:
            features = ttnn.mul(features, gain)
    else:
        rel = ttnn.to_layout(attn._rel_bias(xq, qb=bundle, gain=gain), ttnn.ROW_MAJOR_LAYOUT)
        sink = ttnn.to_layout(sink, ttnn.ROW_MAJOR_LAYOUT)
    limit = int(os.getenv("INKLING_BAND_QUERY_ROWS", "8192"))
    if limit < 128 or limit % 128:
        raise ValueError("Attention query blocks must be a positive multiple of 128")
    direct = False
    piped = False
    ring_page = None
    pages = 0
    if not window and hasattr(rows, "band_global_pages"):
        kc, vc = attn.kv_cache
        pages = kc.shape[0]
        tile = attn.block_size
        for cache, current in ((kc, k), (vc, v)):
            source = ttnn.unsqueeze(current, 0)
            method = os.getenv("INKLING_KV_ROUND", "stock")
            if cache.dtype == ttnn.bfloat4_b and method != "stock":
                from .roundkv import pack_global
                value = pack_global(source, method)
            else:
                value = ttnn.typecast(source, cache.dtype)
            del source
            ttnn.experimental.paged_fill_cache(cache, value, rows.band_global_pages, batch_idx=0)
        recycle_from = 4096 if os.getenv("INKLING_TRIM_PROMPT_ROWS") == "1" else 8192
        if size >= recycle_from and os.getenv("INKLING_PROMPT_RECYCLE") == "1":
            # The global pages already own the live K/V. No state is
            # returned to the caller in the paged path.
            del current, value, k, v
        # Tile-major metadata view only. The reader maps each key tile to its physical page.
        shape = (1, kv, pages * tile, dim)
        keys, values = ttnn.reshape(kc, shape), ttnn.reshape(vc, shape)
    else:
        # The sink's K and V are constant on every sliding visit. The model makes their
        # physical tiles when it binds the caches, before any decode trace (InklingModel._prefill_sink_tiles);
        # one made here would stay allocated after the chunk, where a live trace may write.
        zeros = getattr(attn, "prefill_sink_tiles", None)
        if zeros is None:
            zeros = attn.prefill_sink_tiles = {}
        sink_shape = (1, kv, tile, dim)
        if sink_shape not in zeros:
            zeros[sink_shape] = ttnn.zeros(sink_shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                          device=xq.device())
        zero = zeros[sink_shape]

        # Place only the temporary attention inputs in SRAM. k and v below
        # still contain the unpadded rows used for the decode handoff.
        use_local = False
        if window and tile == 128 and os.getenv("INKLING_SLIDING_INPUT_L1") == "1":
            grid = xq.device().compute_with_storage_grid_size()
            block = (int(os.getenv("INKLING_SLIDING_Q_ROWS", tile)),
                     int(os.getenv("INKLING_SLIDING_K_ROWS", tile)))
            use_local = local_kv_chunk(size, history, (heads, kv, dim, window), (grid.x, grid.y), block)
            # At 8192 rows the full temporary K/V pair would crowd out
            # the position band. Each half needs at most 1024 older keys.
            if (os.getenv("INKLING_RING_GATHER") == "1" and history == 1024
                    and attn.block_size == 64 and begin % 64 == 0
                    and all(tuple(t.shape) == (17, 8, 64, 128) and t.layout == ttnn.TILE_LAYOUT
                            and t.memory_config() == ttnn.DRAM_MEMORY_CONFIG for t in attn.kv_cache)):
                ring_page = (begin // 64) % 17
            # The two small remainders fit the same window as a 1K chunk.
            check_size = 1024 if ring_page is not None and size in (128, 512) else min(size, limit)
            staging = (os.getenv("INKLING_DIRECT_WINDOW") == "1"
                       and (size <= limit or (size in (4224, 8192) and limit == 4096))
                       and local_kv_chunk(check_size, history, (heads, kv, dim, window), (grid.x, grid.y), block)
                       and all(t.layout == ttnn.TILE_LAYOUT and t.memory_config() == ttnn.DRAM_MEMORY_CONFIG
                               for t in (k, v)))
            direct = staging and pack_kv and all(t.dtype == ttnn.bfloat16 for t in (k, v))
            # Keep the original FP32 values for the BFP8 cache writer. Only
            # the temporary operands of the banded attention use BF16.
            piped = (staging and not direct and os.getenv("INKLING_RING_PIPE") == "1"
                     and os.getenv("INKLING_FIXED_RING_READ") == "1"
                     and (not history or ring_page is not None)
                     and all(t.dtype == ttnn.float32 for t in (k, v))
                     and len(attn.kv_cache) == 2 and all(t.dtype == ttnn.bfloat8_b for t in attn.kv_cache))
            direct = direct or piped

        gathered = None
        if (ring_page is not None and not direct and (grid.x, grid.y) == (11, 10)
                and os.getenv("INKLING_FIXED_RING_READ") == "1"
                and all(t.dtype == ttnn.bfloat8_b for t in attn.kv_cache)):
            from ..kv_window import unpack_ring

            gathered = unpack_ring(attn.kv_cache, ring_page)

        def join(current, index):
            pieces = [zero]
            if history:
                pieces.append(gathered[index] if gathered is not None else
                              cached_heads(attn.kv_cache[index], begin, offset, attn.block_size))
            if current.dtype != ttnn.bfloat16:
                current = ttnn.typecast(current, ttnn.bfloat16)
            pieces.append(ttnn.unsqueeze(current, 0))
            if use_local:
                return ttnn.concat(pieces, dim=2, memory_config=ttnn.L1_MEMORY_CONFIG)
            return ttnn.concat(pieces, dim=2)

        if not direct:
            keys, values = join(k, 0), join(v, 1)
            del gathered
    native = Path(__file__).parent / "native"
    ck = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=True,
    )
    # Keep the 4K SDPA work split, including its relative and causal masks.
    # Only the page offsets of Q and the result refer to the parent 8K tensors.
    strides = os.getenv("INKLING_PROMPT_STRIDE", "0")
    if strides not in ("0", "io", "relative", "1"):
        raise ValueError("Expected INKLING_PROMPT_STRIDE=0, io, relative or 1")
    split = size in (4224, 8192) and limit == 4096 and heads == 24 and dim == 128
    parent_io = (split and strides in ("io", "1") and hasattr(ink_cut, "draft_prefix_view")
                 and not q.is_sharded() and q.layout == ttnn.TILE_LAYOUT and q.dtype == ttnn.bfloat16
                 and tuple(q.shape) == (1, heads, size, dim))
    parent_rel = split and strides in ("relative", "1") and features is not None
    if parent_io:
        from .initial_plan import bind_parent

        def local_shape(full, rows=limit):
            # The view supplies metadata for TTNN's factory. The two data movers
            # separately add each head's missing rows and this window's origin.
            step = 128 if size == 4224 else limit
            stacked = ttnn.reshape(full, (size // step, heads, step, dim))
            view = ink_cut.draft_prefix_view(stacked, rows // step)
            if step != rows:
                view = ttnn.reshape(view, (1, heads, rows, dim))
            if view.buffer_address() != full.buffer_address():
                raise RuntimeError("A strided prompt requires shared tensor storage")
            return view

        parent_result = ttnn.empty_like(q)
        local_q, local_result = local_shape(q), local_shape(parent_result)
    pieces = []
    for first in range(0, size, limit):
        stop = min(first + limit, size)
        prior = history + first
        if direct:
            from ..kv_window import stage

            # A truncated prefix shifts the logical key and query origins
            # together. The virtual sink stays at zero. Relative lags and
            # the accumulation order of all reachable key tiles are unchanged.
            origin = None if first else ring_page
            previous = []
            if history and first == 0:
                previous = (list(attn.kv_cache) if origin is not None else
                            [cached_heads(c, begin, offset, attn.block_size) for c in attn.kv_cache])
            if piped:
                from ..kv_window import pipeline

                keys, values = pipeline(k, v, zero, previous, first, stop, ring_page=origin)
            else:
                keys, values = stage(k, v, zero, previous, first, stop, ring_page=origin)
            prior = min(prior, window)
            del previous
        if parent_io:
            if stop - first < limit:
                segment, o = local_shape(q, stop-first), local_shape(parent_result, stop-first)
            else:
                segment, o = local_q, local_result
        else:
            segment = q if stop - first == size else q[:, :, first:stop, :]
            o = ttnn.empty_like(segment)
        qtile = (
            min(stop - first, int(os.getenv("INKLING_PAGED_Q_ROWS", "128")))
            if pages and offset >= 32768
            else (min(stop - first, 128) if pages else tile)
        )
        ktile = int(os.getenv("INKLING_PAGED_K_ROWS", "64")) if pages and offset >= 32768 else tile
        # An 8K prompt is two contiguous 4K query ranges in the compact
        # profile. Pass each range's absolute starting row into the cost model.
        # Later calls can choose a separate partition below, at fixed K.
        measured = ((size in (2048, 4096) and first == 0 and stop == size)
                    or (size in (4224, 8192) and limit == 4096))
        balance = (measured and pages and offset == 0 and not window and heads == 24
                   and os.getenv("INKLING_GLOBAL_BALANCE") == "1" and hasattr(ink_cut, "global_head_range"))
        if pages and offset < 32768:
            if balance and size >= 4096:
                qtile = 256
            qtile = min(stop-first, int(os.getenv("INKLING_INITIAL_Q_ROWS", qtile)))
            ktile = int(os.getenv("INKLING_INITIAL_K_ROWS", ktile))
        if (pages and not window and offset and heads == 24 and kv == 8 and dim == 128
                and tile == 64 and os.getenv("INKLING_CONTINUATION_PLAN") == "1"
                and os.getenv("INKLING_GLOBAL_BALANCE") == "1" and hasattr(ink_cut, "global_head_range")
                and (offset >= 32768 or not os.getenv("INKLING_INITIAL_Q_ROWS"))
                and (offset < 32768 or os.getenv("INKLING_PAGED_Q_ROWS") == "512")):
            height = continuation_query(stop - first, offset, ktile)
            if height:
                qtile = height
                balance = True
        if window:
            qtile = min(stop-first, int(os.getenv("INKLING_SLIDING_Q_ROWS", qtile)))
            ktile = int(os.getenv("INKLING_SLIDING_K_ROWS", ktile))
        if qtile <= 0 or ktile <= 0 or qtile % 32 or ktile % 32 or (stop-first) % qtile:
            raise ValueError("SDPA requires tile-aligned chunks and an even query partition")
        pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=xq.device().compute_with_storage_grid_size(),
            q_chunk_size=qtile,
            k_chunk_size=ktile,
            exp_approx_mode=False,
        )

        width = stop - first
        count = heads
        local = False
        if (features is not None and local_sliding_range(size, width)
                and os.getenv("INKLING_SLIDING_BAND_L1") == "1" and hasattr(ink_cut, "head_range")):
            group = sliding_band_heads(width, heads, window)
            if group:
                local = True
                count = group
        if (features is not None and pages and not window and size >= 4096
                and heads == 24 and kv == 8 and dim == 128 and width == 4096
                and os.getenv("INKLING_GLOBAL_HALF_BAND") == "1"):
            # A head uses only its own relative bias. Keep the full
            # per-head query and key schedule and halve the live band.
            count = 12
        if features is not None:
            # Share the segment views across all the head groups.
            z = features if parent_rel or width == size else features[:, first:stop, :]
            part_sink = sink if parent_rel or width == size else sink[first:stop, :]
            from . import lifted

        for h0 in range(0, heads, count):
            if features is not None:
                band = lifted.project(z, attn.weights.prefill_lifted_weights, part_sink, window,
                                      initial=(history + first == 0), local=local,
                                      first_head=h0, num_heads=count,
                                      source_range=(first, width) if parent_rel else None)
            else:
                band = sdpa_mask(rel, sink, first, width, history, history + size, window, tile, band=True)
            desc = ink_cut.descriptor(
                segment,
                keys,
                values,
                band,
                o,
                pc,
                ck,
                prior,
                tile,
                window,
                str(native / "reader.cpp"),
                str(native / "compute.cpp"),
                pages,
            )
            if balance:
                ink_cut.global_head_range(desc, h0, count, width // qtile, heads, qtile, ktile,
                                          history + first + tile)
            elif count < heads:
                ink_cut.head_range(desc, h0, count, width // qtile, heads)
            if parent_io:
                bind_parent(desc, native / "prompt_writer.cpp", first, width, size)
            tensors = [segment, keys, values, band, o]
            if pages and hasattr(rows, "global_page_map"):
                from .page_map import bind_page_map

                bind_page_map(desc, rows.global_page_map, zero_page=attn.max_num_blocks, physical_pages=pages)
                if prior >= 16384 and os.getenv("INKLING_PREFILL_SUM_BLOCKS", "0") != "0":
                    from .segment import add_segment

                    add_segment(desc, qtile, int(os.environ["INKLING_PREFILL_SUM_BLOCKS"]))
                tensors.append(rows.global_page_map)
            ttnn.generic_op(tensors, desc)
            # The tensor list retains this SRAM allocation until it is
            # deleted, even if the local name for the band is gone.
            del band, tensors, desc
        pieces.append(o)
        if direct:
            del keys, values
    # The output gate and dense projection also use distributed SRAM.
    if not direct:
        del keys, values
    if parent_io:
        out = parent_result
    else:
        out = pieces[0] if len(pieces) == 1 else ttnn.concat(pieces, dim=2)
    headed = ttnn.reshape(out, (heads, size, dim))
    stripe = int(os.getenv("INKLING_PROMPT_HEAD_STRIPE", "0"))
    # Move only the measured P150a transfers into L1. Smaller shapes
    # can switch TTNN's automatic K grouping when the input moves.
    result_l1 = False
    if stripe and headed.dtype == ttnn.bfloat16:
        from ...attention.dense_schedule import local_output_projection

        grid = headed.device().compute_with_storage_grid_size()
        gate_l1, result_l1 = local_output_projection(
            size, (grid.x, grid.y), heads * dim,
            attn.weights.wo.dtype == ttnn.bfloat16 and tuple(attn.weights.wo.shape)[-2:] == (3072, 2304),
        )
        gated = attn_output(headed, bundle, attn._qb.tile("gate"), stripe=stripe, l1=gate_l1)
    else:
        gate_source = ttnn.typecast(bundle, ttnn.float32) if bundle.dtype == ttnn.bfloat16 else bundle
        gated = attn_output(ttnn.typecast(headed, ttnn.float32), gate_source, attn._qb.tile("gate"))
    if size >= 4096 and os.getenv("INKLING_RELEASE_ATTN_TMP") == "1":
        # CQ0 consumed all head views. Release their full parents before
        # asking the output projection for its wide FP32 result.
        del q, segment, o, pieces, headed, out
        if parent_io:
            del local_q, local_result, parent_result
        if features is not None:
            del z, part_sink, features
        del sink
    # Paged global attention has already committed these rows to the private cache.
    state = (
        None
        if pages
        else (
            HeadMajorKV((k, v))
            if cache_heads_first
            else (ttnn.permute(k, (1, 0, 2)), ttnn.permute(v, (1, 0, 2)))
        )
    )
    return attn._project_rows(gated, attn.weights.wo, ttnn.float32, l1_output=result_l1), state
