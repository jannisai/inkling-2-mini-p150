# SPDX-License-Identifier: MIT
"""Several rows of one sequence in one grouped decode step: an MTP verification decodes the anchor and its proposals
(consecutive positions) together, alone or next to other requests. Such rows share what their sequence carries:
the convolution histories from token to token, the sink column within the step, the K/V caches. The grouped step's
programs that keep state per request run them wave by wave (depth_waves), and give each row past the first its own
sink column (RowView). Original to this repository; used by tt/multi_stream.py (grouped_body) and tt/layer.py
(convolve_rows). global_rows: a full-attention visit of all rows with one attention program."""
import os

import ttnn


def row_depths(owners):
    """Several rows of one sequence in one step (an MTP verification: the anchor and its proposals, in position
    order) share what their sequence carries from token to token: the convolution histories, and within the step
    the sink column. owners[i] holds row i's (its slot's layer, attention or convolution). The depth of a row: how
    many rows of its sequence come before it."""
    depth, seen = [], {}
    for owner in owners:
        d = seen.get(id(owner), 0)
        depth.append(d)
        seen[id(owner)] = d + 1
    return depth


def depth_waves(depths):
    """The rows by depth, in order: wave d holds the d-th row of every sequence, so that one program of a wave sees
    each history once and the waves in turn chain them. None when every row is its own sequence."""
    if max(depths, default=0) == 0:
        return None
    return [[i for i, d in enumerate(depths) if d == wave] for wave in range(max(depths) + 1)]


class RowView:
    """An attention as row `depth` (1 or more) of its sequence sees it in a step of several rows of that sequence:
    its own sink column, which the head program writes and the attention reads within the step like the one the
    attention keeps (row 0's); everything else is the attention's. Made outside a trace capture first (the eager
    step), then reused."""

    def __init__(self, attention, depth):
        sinks = attention.__dict__.setdefault("_row_sinks", [])
        while len(sinks) < depth:
            sinks.append(ttnn.allocate_tensor_on_device(attention.sink_buf.spec, attention.sink_buf.device()))
        self.__dict__["_attention"] = attention
        self.__dict__["sink_buf"] = sinks[depth - 1]

    def __getattr__(self, name):
        return getattr(self.__dict__["_attention"], name)


def _out_input(row_io, count, tensor, stream_out):
    # Only dense streams read this transient output directly. Keep the
    # existing zero-padded buffers for all other consumers.
    if stream_out and os.getenv("INKLING_OUTPUT_SRAM") == "1":
        from .kernels.slot_row_transfer import projection_rows

        return projection_rows(tensor.device(), count, 24 * 128)
    return row_io.rows("out_input", count, 24 * 128, ttnn.bfloat16) if row_io is not None else None


def sliding_rows(attentions, combined, bundles, projected, contexts, fuse_output, row_io, *,
                 joined=None, stream_out=False):
    """The head programs (INKLING_SLIDING_HEADS) and the fused attention (INKLING_ATTN_ROW) of one visit's rows, where
    the switches and the visit allow them: (heads per row or None, whether the head programs wrote the cache rows,
    the gated rows [1,1,R,3072] or None, the bundles per row). contexts: each row's (position, page table).

    Rows of one sequence (row_depths): their K and V head programs run wave by wave, and each row past the first
    has its own sink column (RowView). A full-attention visit runs its rows one after the other (grouped_body's
    loop), which chains them as it is."""
    from .kernels.offer_width import history_width
    first = attentions[0]
    n = len(attentions)
    heads = [None] * n
    cached_kv = False
    depths = row_depths(attentions)
    waves = depth_waves(depths) if first.config.is_sliding else None
    views = attentions if waves is None else [a if d == 0 else RowView(a, d) for a, d in zip(attentions, depths)]
    if (os.getenv("INKLING_SLIDING_HEADS") == "1" and combined is not None
            and first.config.is_sliding and all(item is not None for item in projected)):
        from .kernels.slot_heads import cache_rows, can_group, chain_limit, prepare, prepare_chunks
        if all(can_group(a) for a in attentions):
            if bundles is None:
                bundles = [combined[:, :, i:i+1, :] for i in range(n)]
            caches = cache_rows(attentions, contexts)
            # The head program can write bf16 directly. A packed cache
            # must instead update all faces of a tile under one writer.
            packed = caches is None and first.kv_cache[0].dtype == ttnn.bfloat8_b
            max_depth = history_width()
            chain = (waves is not None and os.getenv("INKLING_VERIFY_HEAD_CHAIN") == "1"
                     and n <= chain_limit(first) and max(depths) < max_depth and (caches is not None or packed)
                     and all(op.n_state == 3 and op.dense(8) for a in attentions
                             for op in (a.weights.k_conv.head, a.weights.v_conv.head)))
            if waves is not None and max(depths) >= 3 and not chain:
                # The chain saves displaced input rows in the history padding.
                # Processing these rows as separate calls would silently lose it.
                raise ValueError("Wide verification requires chained sliding heads")
            if chain:
                heads = prepare(views, bundles, projected, caches=caches, chain=True)
            elif waves is None:
                heads = prepare_chunks(attentions, bundles, projected, caches=caches)    # groups of up to 8
            else:
                for wave in waves:
                    done = prepare_chunks([views[i] for i in wave], [bundles[i] for i in wave],
                                          [projected[i] for i in wave],
                                          caches=None if caches is None else [caches[i] for i in wave])
                    for i, head in zip(wave, done):
                        heads[i] = head
            cached_kv = caches is not None
            if packed:
                from .kernels import kv_tiles
                groups = cache_row_groups(attentions, [row[2:4] for row in heads], contexts)
                if groups is None:
                    raise ValueError("Packed sliding cache requires compatible tiled key and value heads")
                kv_tiles.write(groups)
                cached_kv = True
    arow = None
    if cached_kv and fuse_output and bundles is not None and os.getenv("INKLING_ATTN_ROW") == "1":
        # INKLING_ATTN_ROW: the sliding attention of every slot (scores, relative bias, mask, softmax with the
        # sink, values, output gate) as one program that writes the gated rows the output projection reads;
        # no mask program, attention program, gate program or row gather. The cache rows are written already.
        from .kernels import attn_row
        rows = attn_row.request_rows(views, heads, bundles, contexts)
        gate_tile = first._qb.tile("gate")
        if rows is not None and attn_row.fits_chunks(rows, gate_tile):
            # One program, or consecutive groups of requests where their workers do not fit one (9 or more).
            out = _out_input(row_io, len(rows), rows[0][0], stream_out)
            if joined is not None:
                arow = joined.add(attn_row, rows, gate_tile, first.config.scaling, out)
            else:
                arow = attn_row.attend_chunks(rows, gate_tile, first.config.scaling, out=out)
    if waves is not None and arow is None:
        raise ValueError("Rows of one sequence in a sliding visit need the head programs' cache rows and attn_row "
                         "(INKLING_SLIDING_HEADS, INKLING_HEADROWS_CACHE_WRITE and INKLING_ATTN_ROW)")
    return heads, cached_kv, arow, bundles


def global_rows(attentions, prepared, bundles, projected, contexts, fuse_output, row_io, *,
                 joined=None, stream_out=False):
    """INKLING_GROUP_GLOBAL_ATTN=1 (read at every call): a full-attention visit of R rows (at least
    INKLING_GROUP_GLOBAL_ATTN_MIN_ROWS, default 2) with ONE attention program for all of them (tt/kernels/attn_full.py)
    in place of each row's relative mask program, position-bounded attention and gate program. Each row still runs
    its query head program (q, the relative heads and the sink, into its own sink column: RowView for rows of one
    sequence) and its K and V programs with the cache updates, in row order: rows of one sequence chain their
    convolution histories and write consecutive positions, and the attention of row r reads keys up to its own
    position only. Returns the gated rows [1,1,R,3072] the output projection reads, or None (switched off, or a row
    the program does not take; decided before any program of the visit runs). prepared: each row's (x_q, x_k, x_v);
    bundles: each row's Q bundle; projected: each row's K and V rows (the dense stream's); contexts: each row's
    (position, page table, options)."""
    from .kernels import attn_full, attn_row

    first = attentions[0]
    n = len(attentions)
    if (os.getenv("INKLING_GROUP_GLOBAL_ATTN") != "1" or first.config.is_sliding or not fuse_output
            or bundles is None or n < int(os.getenv("INKLING_GROUP_GLOBAL_ATTN_MIN_ROWS", "2")) or n > 32
            or any(item is None for item in projected)):
        return None
    taus = []
    for attention, bundle, (position, pages, _options) in zip(attentions, bundles, contexts, strict=True):
        cfg = attention.config
        if (position is None or pages is None or bundle is None or attention._qb is None
                or getattr(attention.weights, "attn_row_table", None) is None or not attention.group_query_heads
                or attention._q_head is None or attention._rel_head_mask is None or attention._sink_col is None
                or (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim) != (24, 8, 128)
                or not attention._sink_col.fits(bundle, attention.sink_buf, attention._qb.tile("sink"))):
            return None
        tau = attention._head_tau(position)
        if tau is None and attention.apply_log_scale:
            return None                                # the log scale would need a program of its own
        k_cache, v_cache = attention.kv_cache
        if attn_full.tile_bytes(k_cache.dtype) is None or attn_full.tile_bytes(v_cache.dtype) is None:
            return None
        taus.append(tau)
    depths = row_depths(attentions)
    views = [a if d == 0 else RowView(a, d) for a, d in zip(attentions, depths)]
    sinks = [view.sink_buf for view in views]
    # INKLING_GROUP_GLOBAL_HEADS=1 (read at every call): the query side of all rows as one program
    # (slot_heads.full_queries) and the K and V norms of all rows as one (headrows.normalize_rows), in place of two
    # head programs a row. The K and V convolutions still run row by row, in row order.
    grouped_heads = (os.getenv("INKLING_GROUP_GLOBAL_HEADS") == "1"
                     and all(attention._global_kv_heads is not None for attention in attentions))
    if grouped_heads:
        from .kernels.slot_heads import full_queries
        heads = full_queries(attentions, bundles, sinks, taus)
    else:
        from .kernels.headrows import query_bundle_outputs
        heads = []
        for attention, bundle, sink, tau in zip(attentions, bundles, sinks, taus):
            offsets = (attention._qb.tile("q"), attention._qb.tile("rel"), attention._qb.tile("sink"))
            heads.append(query_bundle_outputs(bundle, attention._q_head if tau is None else attention._q_head_tau,
                                              attention._rel_head_mask, attention._sink_col, sink, offsets, tau=tau))
    posts = None
    if grouped_heads:
        # INKLING_GROUP_GLOBAL_KV=1 (read at every call): the K and V convolutions of all rows as few programs
        # (convolve_full_rows) and every row's cache rows as one program (kernels/kv_tiles.py).
        grouped_kv = os.getenv("INKLING_GROUP_GLOBAL_KV") == "1"
        posts = convolve_full_rows(attentions, prepared, projected) if grouped_kv else None
        if posts is None:
            posts = [attention.convolved_kv(x_k, x_v, kv)
                     for attention, (_x_q, x_k, x_v), kv in zip(attentions, prepared, projected)]
        if any(post is None for post in posts):
            raise ValueError("INKLING_GROUP_GLOBAL_HEADS: a full-attention row whose K and V take another path")
        from .kernels.headrows import normalize_rows
        kv_rows = normalize_rows(*first._global_kv_heads, [k for k, _ in posts], [v for _, v in posts])
        cache_groups = cache_row_groups(attentions, kv_rows, contexts) if grouped_kv else None
        if cache_groups is not None:
            from .kernels import kv_tiles
            kv_tiles.write(cache_groups)
    rows = []
    for i, (attention, (_x_q, x_k, x_v), bundle, (position, pages, _options), sink) in enumerate(
            zip(attentions, prepared, bundles, contexts, sinks)):
        if posts is not None:
            if cache_groups is None:
                k_d, v_d = kv_rows[i]
                attention.write_cache_rows(k_d, v_d, position, pages)
        else:
            k_d, v_d = attention._kv(x_k, x_v, decode=True, projected=projected[i],
                                     cache_rows=attention._global_cache_rows(position, pages))
            if not attention.kv_rows_written:
                attention.write_cache_rows(k_d, v_d, position, pages)
        q, relative = heads[i]
        row = (q, relative, attn_row.layer_table(attention.weights), *attention.kv_cache, position, pages, sink,
               bundle)
        gate_tile = attention._qb.tile("gate")
        if not attn_full.fits(*row, gate_tile):
            raise ValueError("INKLING_GROUP_GLOBAL_ATTN: a full-attention row the program does not take (its query or "
                             "relative heads, caches or page table)")
        rows.append(row)
    if not attn_full.fits_chunks(rows, gate_tile):
        raise ValueError("INKLING_GROUP_GLOBAL_ATTN: the rows of a full-attention visit differ in layout")
    out = _out_input(row_io, n, rows[0][0], stream_out)
    if joined is not None:
        return joined.add(attn_full, rows, gate_tile, first.config.scaling, out)
    return attn_full.attend_chunks(rows, gate_tile, first.config.scaling, out=out)


def cache_row_groups(attentions, kv_rows, contexts):
    """The groups of kernels/kv_tiles.write for a full visit's rows: one per attention (a request, or the rows of
    one sequence: they share their caches; each row brings its own page table, as a verification's rows do), its
    rows in row order. None where kv_tiles does not take them (then each row writes its own)."""
    from .kernels import kv_tiles

    groups, index = [], {}
    for attention, (k_d, v_d), context in zip(attentions, kv_rows, contexts, strict=True):
        position, pages = context[:2]
        key = id(attention)
        if key not in index:
            index[key] = len(groups)
            groups.append((*attention.kv_cache, []))
        groups[index[key]][2].append((k_d, v_d, position, pages))
    return groups if kv_tiles.fits(groups) else None


def convolve_full_rows(attentions, prepared, projected):
    """INKLING_GROUP_GLOBAL_KV: the K and V convolutions of a full-attention visit's rows (Attention.convolved_kv's
    work for each) as few programs: the dynamic taps of K and of V with one row projection program per 8 rows
    (INKLING_GROUP_TAP_ROWS=1; the rows of a visit share the layer's tap weights), then the convolutions of
    each wave of rows (rows of one sequence one after another: each convolves with the row before it) as ONE
    decode_conv program for K and V of every row of the wave. The same bits as one row at a time. Returns [(k_post, v_post)] per row, or None
    where a row's convolutions take another path or the rows' tensors differ in layout (decided before any program
    runs)."""
    import ttnn

    from .kernels import decode_conv

    convs = []
    for attention, (_x_q, x_k, x_v), kv in zip(attentions, prepared, projected):
        if not attention.convolves_kv(x_k, kv):
            return None
        pair = (attention.weights.k_conv, attention.weights.v_conv)
        for conv, x, lin in zip(pair, (x_k, x_v), kv):
            if (getattr(conv, "tap_proj", None) is None or os.getenv("INKLING_GLOBAL_TAP_PROJ") != "1"
                    or os.getenv("INKLING_DECODE_DYNAMIC_TAPS") != "1" or (conv.k, conv.hd, conv.C) != (4, 128, 1024)
                    or not conv.tap_proj.fits(x, conv.tap_weight) or lin.dtype != ttnn.float32
                    or tuple(lin.shape) != (1, 1, 1, 1024)):
                return None
        convs.append(pair)
    first_pair = convs[0]
    if any(pair[k].tap_proj is not first_pair[k].tap_proj or pair[k].tap_weight is not first_pair[k].tap_weight
           or pair[k].scale != first_pair[0].scale for pair in convs for k in (0, 1)):
        return None
    depths = row_depths(attentions)
    waves = sorted(set(depths))
    placement = lambda group: [list(ttnn.TensorAccessorArgs(t).get_compile_time_args()) for t in group[:3]]  # noqa: E731
    reference = placement((projected[0][0], first_pair[0].state, first_pair[0].static_all))
    for pair, kv in zip(convs, projected):
        for conv, lin in zip(pair, kv):
            if placement((lin, conv.state, conv.static_all)) != reference:
                return None
    # The dynamic taps stay in input order, with one result per kind and row.
    from .kernels.rowproj import projection_rows
    limit = projection_rows()
    taps = []
    for kind in (0, 1):
        proj, weight = first_pair[kind].tap_proj, first_pair[kind].tap_weight
        inputs = [x[1 + kind] for x in prepared]
        out = []
        for start in range(0, len(inputs), limit):
            chunk = inputs[start:start + limit]
            several = len(chunk) > 1 and os.getenv("INKLING_GROUP_TAP_ROWS") == "1"
            out.extend(proj.request_rows(chunk, weight) if several else [proj(x, weight) for x in chunk])
        taps.append(out)
    if any(placement((t,) * 3) != placement((taps[0][0],) * 3) for kind in taps for t in kind):
        return None                                    # nothing has changed state yet
    posts = [None] * len(attentions)
    # Each K/V sequence has an independent history. Process complete
    # groups only, preserving the input order within each one. The
    # old wave logic still handles a group with any short member.
    limit = 8 if (os.getenv("INKLING_VERIFY_FOUR") == os.getenv("INKLING_VERIFY_EIGHT") == "1") else 4
    if os.getenv("INKLING_VERIFY_CONV") == "1" and 2 <= len(waves) <= limit:
        span = len(waves)
        groups = {}
        for i, owner in enumerate(attentions):
            groups.setdefault(id(owner), []).append(i)
        if all(len(indices) == span for indices in groups.values()):
            order = [i for indices in groups.values() for i in indices]
            inputs = [(projected[i][k], convs[i][k].state, convs[i][k].static_all, taps[k][i])
                      for k in (0,1) for i in order]
            if (all(seq[1].buffer_address() == inputs[j//span*span][1].buffer_address() and
                    seq[2].buffer_address() == inputs[j//span*span][2].buffer_address()
                    for j, seq in enumerate(inputs))
                    and len({t[1].buffer_address() for t in inputs}) == len(inputs)//span):
                outputs = None
                if os.getenv("INKLING_TIME_ROWS") == "1":
                    from .kernels import conv_rows
                    outputs = conv_rows.heads(inputs, first_pair[0].scale, span)
                if outputs is None:
                    outputs = decode_conv._run(*inputs[0], first_pair[0].scale, requests=inputs, span_length=span)
                for j,i in enumerate(order):
                    posts[i] = (outputs[j],outputs[len(order)+j])
                    for conv in convs[i]:
                        conv._decode_form = "chain"
                return posts
    for depth in waves:
        wave = [i for i, d in enumerate(depths) if d == depth]
        groups = [(projected[i][kind], convs[i][kind].state, convs[i][kind].static_all, taps[kind][i])
                  for kind in (0, 1) for i in wave]
        outputs = decode_conv._run(*groups[0][:4], first_pair[0].scale, requests=groups)
        for j, i in enumerate(wave):
            posts[i] = (outputs[j], outputs[len(wave) + j])
            for conv in convs[i]:
                conv._decode_form = "chain"
    return posts
