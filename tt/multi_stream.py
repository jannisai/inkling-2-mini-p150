# SPDX-License-Identifier: MIT
"""Host-sampled continuous decode. Each physical slot owns convolution history and a decoder trace."""
import copy
import os
import time

import torch
import ttnn

from .block_attention import BundleRequest, bundle_rows_many
from .sequence_rows import global_rows, sliding_rows
from .trace_guard import describe, footprint


try:
    from models.tt_transformers.tt.common import copy_host_to_device
except ImportError:                     # the simulator checks import this module without that package
    def copy_host_to_device(*args, **kwargs):
        from models.tt_transformers.tt.common import copy_host_to_device as copy
        return copy(*args, **kwargs)


def fork_slot(model):
    slot = copy.copy(model)
    slot.layers = []
    for layer in model.layers:
        other = copy.copy(layer)
        other.passes = []
        for state in layer.passes:
            fork = copy.copy(state)
            fork.attn = state.attn.fork()
            fork.attn.kv_cache = state.attn.kv_cache
            fork.post_attn_conv = state.post_attn_conv.fork()
            fork.post_mlp_conv = state.post_mlp_conv.fork()
            other.passes.append(fork)
        other.attn = other.passes[0].attn
        slot.layers.append(other)
    if slot.long_context:
        slot.allocate_private_slot_cache()
    return slot


def tail_inputs(visits):
    """The attention inputs of a sliding visit without messages that the previous visit's row chains made for every
    request (layer.expert_tails: the mix through the visit's input norm, kept by the bank), as the one-request path
    takes them (InklingDecoderLayer.attention_inputs); None where a request has none."""
    from .block_attention import DecodeRows
    rows = []
    for layer, h, bank, _, _, messages in visits:
        if messages is not None or not layer.is_sliding or not isinstance(bank, DecodeRows):
            return None
        row = bank.normed(h, layer.ln_q)
        if row is None:
            return None
        rows.append((row, row, row))
    return rows


def grouped_attention_inputs(visits, *, spans=None, panels=None):
    from .block_attention import mix_request_banks
    ready = tail_inputs(visits)
    if ready is not None:
        return ready
    # A full controller tile shares the gate weights across two decode
    # waves. Keep the mix reduction geometry of each input wave unchanged.
    mixed = []
    for start, end in spans or ((0, len(visits)),):
        wave = visits[start:end]
        result = mix_request_banks([v[0].attention_input for v in wave],
                                   [v[2] for v in wave], [v[1] for v in wave])
        mixed.extend(result if result is not None else [None] * len(wave))
    if (os.getenv("INKLING_STREAM_NORM") == "1" and
            all(layer.group_attention_norm(h) for layer, h, *_ in visits)):
        from .attention.operations import _rownorm_unweighted
        from .kernels.rownorm import normalize_many
        bases = []
        inputs = {}
        for (layer, h, bank, _, _, messages), group in zip(visits, mixed):
            if group is None:
                group = layer.attention_input.rows(bank, h) if layer.attention_input is not None else [h]
            group = group if len(group) == 3 else [group[0]] * 3
            bases.append(group)
            if messages is not None:
                for row in (*group, *messages[:3]):
                    inputs[id(row)] = row
        normalized = {}
        if inputs:
            eps = visits[0][0].q_gate.eps
            # The unit rows the previous visit's row chains made of the mixes (layer.expert_tails) and the pass's one
            # program of the messages (Messages.normalized, unit_rows) are kept.
            for (layer, h, bank, _, _, messages), group in zip(visits, bases):
                unit = bank.unit_of(group[0], eps) if hasattr(bank, "unit_of") else None
                if unit is not None:
                    normalized[id(group[0])] = unit
                if getattr(messages, "normalized", None) is not None and messages.eps == eps:
                    normalized.update((id(m), u) for m, u in zip(messages[:3], messages.normalized[:3]))
            missing = [row for key, row in inputs.items() if key not in normalized]
            if missing:
                ops = [_rownorm_unweighted(row, eps) for row in missing]
                for start in range(0, len(missing), 96):
                    part = missing[start:start+96]
                    norms = normalize_many(part, ops[start:start+96], ttnn.float32)
                    normalized.update(zip(map(id, part), norms))
        if inputs and all(v[5] is not None for v in visits):
            from .layer import grouped_gate_rows
            fused = grouped_gate_rows(
                [(gate, base, message, norm) for (layer, _, _, _, _, msg), group in zip(visits, bases)
                 for gate, base, message, norm in zip((layer.q_gate, layer.k_gate, layer.v_gate), group, msg[:3],
                                                      (layer.ln_q, layer.ln_k, layer.ln_v))],
                normalized, len(visits), **({"panels": panels} if panels is not None else {}))
            if panels is not None and fused is panels:
                return panels
            if fused is not None:                     # a row's q, k and v rows, normed, from one program
                return [tuple(fused[3 * i:3 * i + 3]) for i in range(len(visits))]
        pending = None
        if os.getenv("INKLING_STREAM_MESSAGE_CONTROLLER") == "1" and all(v[5] is not None for v in visits):
            from .kernels.request_messages import gated_rows
            requests = []
            norm_groups = []
            for (layer, _, _, _, _, msg), group in zip(visits, bases):
                gates = (layer.q_gate, layer.k_gate, layer.v_gate)
                norms = (layer.ln_q._rownorm, layer.ln_k._rownorm, layer.ln_v._rownorm)
                requests.append([(gate,h,m,normalized[id(h)],normalized[id(m)]) for gate,h,m in zip(gates,group,msg)])
                norm_groups.append(norms)
            values = gated_rows(requests)
            if values is not None:
                pending = [list(zip(row,norms)) for row,norms in zip(values,norm_groups)]
        if pending is None:
            pending = [layer.attention_inputs(h, bank, msg, mixed=group, normalized=normalized, defer_norm=True)
                       for (layer, h, bank, _, _, msg), group in zip(visits, bases)]
        # Sliding layers can reuse the same weighted normalization for Q, K and V.
        unique = {(id(row), id(op)): (row, op) for group in pending for row, op in group}
        rows, ops = zip(*unique.values())
        result = dict(zip(unique, normalize_many(rows, ops, ttnn.bfloat16)))
        return [tuple(result[id(row), id(op)] for row, op in group) for group in pending]
    return [layer.attention_inputs(h, bank, msg, mixed=rows)
            for (layer, h, bank, _, _, msg), rows in zip(visits, mixed)]


def group_stream(first, prepared):
    """INKLING_GROUP_DENSE_STREAM=1: the packed decode weights (tt/kernels/dense_stream.py) of this visit's attention
    layer for the requests' rows together, or None. Needs the Q bundle, the dense stream built and switched on,
    2 to 16 requests and bf16 decode rows for Q, K and V."""
    if os.getenv("INKLING_GROUP_DENSE_STREAM") != "1" or first._qb is None or not 2 <= len(prepared) <= 16:
        return None
    stream = first._stream()
    if stream is None:
        return None
    shape = (1, 1, 1, stream.q.k)
    if not all(tuple(x.shape) == shape and x.dtype == ttnn.bfloat16 for row in prepared for x in row):
        return None
    return stream


def _sliding_count(count):
    """The grouped sliding masks and attention take 2, 4 or 8 requests; with INKLING_GROUP_SLIDING_ALL_COUNTS=1
    every count from 2 to 8."""
    return count in (2, 4, 8) or (2 <= count <= 8 and os.getenv("INKLING_GROUP_SLIDING_ALL_COUNTS") == "1")


def _gather(row_io, role, rows):
    """One [1,1,R,K] tensor of R decode rows: the slot row transfer when there is one, else a concatenation."""
    return row_io.gather(role, rows) if row_io is not None else ttnn.concat(rows, dim=2)


def _stream_input(row_io, role, rows):
    if os.getenv("INKLING_QKV_SRAM") == "1":
        from .kernels.slot_row_transfer import gather_projection

        local = gather_projection(rows)
        if local is not None:
            return local
    return _gather(row_io, role, rows)


def _gather_qkv(prepared, row_io, prefix=""):
    queries, keys, values = (list(column) for column in zip(*prepared))
    packed_q = _stream_input(row_io, prefix + "q_input", queries)
    packed_k = packed_q if all(k is q for q, k in zip(queries, keys)) else _stream_input(row_io, prefix + "k_input", keys)
    packed_v = (packed_k if all(v is k for k, v in zip(keys, values)) else
                packed_q if all(v is q for q, v in zip(queries, values)) else _stream_input(row_io, prefix + "v_input", values))
    return packed_q, packed_k, packed_v


def _projection_tiles(attentions, count):
    """Only send 1x32 tiles to programs which read one FP32 row explicitly."""
    if os.getenv("INKLING_QKV_ROW_TILES") != "1" or not 2 <= count <= 32:
        return False
    if attentions[0].config.is_sliding:
        from .kernels.slot_heads import can_group

        return (os.getenv("INKLING_SLIDING_HEADS") == "1" and os.getenv("INKLING_ATTN_ROW") == "1"
                and os.getenv("INKLING_HEADROWS_CACHE_WRITE") == "1" and all(map(can_group, attentions)))
    # The dynamic convolutions, grouped heads and full attention accept
    # the compact projections. TTNN decompositions need padded tiles.
    switches = ("INKLING_GROUP_GLOBAL_ATTN", "INKLING_GROUP_GLOBAL_HEADS", "INKLING_GLOBAL_KV_HEADS",
                "INKLING_GROUP_GLOBAL_KV", "INKLING_GLOBAL_TAP_PROJ", "INKLING_DECODE_DYNAMIC_TAPS")
    return (all(os.getenv(key) == "1" for key in switches)
            and int(os.getenv("INKLING_GROUP_GLOBAL_ATTN_MIN_ROWS", "2")) <= 2
            and all(a.group_query_heads and a._global_kv_heads is not None and a._sink_col is not None
                    and getattr(a.weights, "attn_row_table", None) is not None for a in attentions))


def _projection_outputs(attentions, stream, device, compact):
    from .kernels.dense_stream import projection_rows, row_rows

    count = len(attentions)
    if compact:
        return [projection_rows(device, count, matrix.width) for matrix in (stream.q, stream.k, stream.v)]
    return [row_rows(device, role, count, matrix.width)
            for role, matrix in (("group_q", stream.q), ("group_k", stream.k), ("group_v", stream.v))]


def _tail_panels(first, visits):
    """Previous expert tail prepared one shared input for a sliding wave."""
    if not (os.getenv("INKLING_TAIL_QKV") == "1" and os.getenv("INKLING_QKV_SRAM") == "1"
            and os.getenv("INKLING_GROUP_DENSE_STREAM") == "1" and first.config.is_sliding
            and os.getenv("INKLING_DECODE_REUSE_BANK") == "1"
            and first._qb is not None and 2 <= len(visits) <= 16):
        return None
    shared = None
    for i, (layer, h, bank, _, _, msg) in enumerate(visits):
        rec = getattr(bank, "_tail_projection", None)
        if (msg is not None or rec is None or rec[1] != i or rec[2] is not h or rec[3] is not layer.ln_q
                or (shared is not None and shared is not rec[0])):
            return None
        shared = rec[0]
    if shared.shape[2] != len(visits):
        return None
    stream = first._stream()
    if stream is None or any(weight.k != 2304 for weight in (stream.q, stream.k, stream.v)):
        return None
    return [[shared] for _ in range(3)]


def _gate_panels(first, visits):
    """Offer a sliding visit's gate three dense-stream inputs in place of private rows."""
    if not (os.getenv("INKLING_FUSE_GATE_PANELS") == "1" and os.getenv("INKLING_GATE_PANELS") == "1"
            and os.getenv("INKLING_QKV_SRAM") == "1" and os.getenv("INKLING_GROUP_DENSE_STREAM") == "1"
            and os.getenv("INKLING_ATTN_ROW") == "1" and first.config.is_sliding and first._qb is not None
            and 2 <= len(visits) <= 16 and all(v[5] is not None for v in visits)):
        return None
    stream = first._stream()
    if stream is None or any(weight.k != 2304 for weight in (stream.q, stream.k, stream.v)):
        return None
    from .kernels.slot_row_transfer import projection_rows

    device = stream.q.tensor.device()
    return [[projection_rows(device, len(visits), 2304)] for _ in range(3)]


def _gate_rows(panels, count):
    """Recover the ordinary Q/K/V rows if a consumer declines a fused visit."""
    return [tuple(column[0][:, :, i:i+1, :] for column in panels) for i in range(count)]


def _attention_wave(slots, visits, row_io, *, lead=None):
    """Consume this wave before reusing any persistent row-transfer buffers."""
    attentions = [layer.passes[p].attn for layer, h, bank, p, ctx, msg in visits]
    first = attentions[0]
    combined = None
    bundles = None
    projected = [None] * len(slots)
    panels = _tail_panels(first, visits)
    if panels is not None:
        prepared = panels
    else:
        panels = _gate_panels(first, visits)
        prepared = grouped_attention_inputs(visits, panels=panels)
    direct = panels is not None and prepared is panels
    stream = first._stream() if direct else group_stream(first, prepared)
    compact = False
    if stream is not None:
        # The Q bundle, K and V rows of all requests from one read of the packed weights: one program, each
        # request's rows written to its own buffers (no slices). Same columns as the bundle below.
        # The gate program may decline the panels. Its ordinary row path
        # and visits without messages still use the gather.
        if direct:
            packed_q, packed_k, packed_v = (panel[0] for panel in panels)
        else:
            packed_q, packed_k, packed_v = _gather_qkv(prepared, row_io)
        device = packed_q.device()
        compact = _projection_tiles(attentions, len(slots))
        owned = _projection_outputs(attentions, stream, device, compact)
        streamed = stream.qkv_rows(packed_q, packed_k, packed_v, first.ck, owned,
                                   **({"lead": lead} if lead is not None else {}))
        if lead is not None and os.getenv("INKLING_TAIL_QKV") == "1":
            # Q/K/V is the last consumer. A second full shard would compete
            # with attention scratch space when both projections use BFP8.
            lead.release()
        if streamed is None:
            if direct:
                prepared = _gate_rows(panels, len(visits))
                direct = False
            stream = None
        else:
            bundles = list(streamed[0])
            projected = list(zip(streamed[1], streamed[2]))
            combined = packed_q                           # marks the fused bundle path below
    if stream is None and first._qb is not None:
        queries = [q for q, k, v in prepared]
        packed = row_io.gather("q_input", queries) if row_io is not None else ttnn.concat(queries, dim=2)
        combined = first._bundle(packed)
        bundles = row_io.scatter("q_bundle", combined, len(slots)) if row_io is not None else None
    fuse_output = combined is not None
    if (stream is None and first.config.is_sliding and os.getenv("INKLING_PAIRED_REQUEST_KV") == "1"
            and os.getenv("INKLING_ROWPROJ_SPLIT_READ") == "1"
            and first.rp_k is not None and first.rp_v is not None
            and (first.rp_k.K, first.rp_k.N) == (2304, 1024)):
        width = 8 if os.getenv("INKLING_WIDE_REQUEST_KV") == "1" else 2
        for start in range(0, len(slots), width):
            group = prepared[start:start+width]
            if len(group) == 1:
                continue
            _, keys, values = zip(*group)
            if (all(first.rp_k.fits(x, first.weights.wk) for x in keys)
                    and all(first.rp_v.fits(x, first.weights.wv) for x in values)):
                spans = int(os.getenv("INKLING_PACK_REQUEST_KV", "0"))
                if (spans in (2, 4) and len(keys) in (2, 4, 8)
                        and len(keys) >= int(os.getenv("INKLING_PACK_REQUEST_KV_MIN_ROWS", "2"))):
                    from .kernels.request_kv_inputs import project
                    keys, values = project(first, keys, values, spans)
                else:
                    keys = first.rp_k.request_rows(keys, first.weights.wk)
                    values = first.rp_v.request_rows(values, first.weights.wv)
                projected[start:start+len(group)] = zip(keys, values)
    group_sliding = (os.getenv("INKLING_GROUP_SLIDING_SDPA") == "1" and first.config.is_sliding
                     and slots[0].long_context and _sliding_count(len(slots)) and fuse_output
                     and (first.config.num_heads, first.config.num_kv_heads, first.config.head_dim) == (24, 8, 128))
    stream_out = stream is not None
    heads, cached_kv, arow, bundles = sliding_rows(attentions, combined, bundles, projected,
                                                   [visit[4][:2] for visit in visits], fuse_output, row_io,
                                                   stream_out=stream_out)
    if arow is None and not first.config.is_sliding:
        # INKLING_GROUP_GLOBAL_ATTN: the full attention of all rows as one program (sequence_rows.global_rows)
        arow = global_rows(attentions, prepared, bundles, projected, [visit[4] for visit in visits], fuse_output,
                           row_io, stream_out=stream_out)
    if compact and stream is not None and arow is None:
        raise ValueError("A 1x32 projection needs grouped attention. Set INKLING_QKV_ROW_TILES=0 for padded rows.")
    if direct and arow is None:
        prepared = _gate_rows(panels, len(visits))
    masks = None
    if (arow is None and os.getenv("INKLING_GROUP_SLIDING_RELBIAS") == "1" and first.config.is_sliding
            and slots[0].long_context and _sliding_count(len(slots)) and all(h is not None for h in heads)):
        from .kernels.group_relbias import grouped_masks
        masks = grouped_masks([(a._relbias, h[1], v[4][0], a.weights.rel_table)
                               for a, h, v in zip(attentions, heads, visits)])
    outs, active_bundles = [], []
    for i, (attn, qkv, visit) in enumerate(zip(attentions, prepared, visits)):
        if arow is not None:
            break
        pos, table, shared = visit[4]
        if bundles is not None:
            bundle = bundles[i]
        else:
            bundle = combined[:, :, i:i+1, :] if combined is not None else None
        if group_sliding:
            active_bundles.append(bundle)
        outs.append(attn.decode(*qkv, pos, table, shared, qb=bundle, return_gated=fuse_output,
                                projected_kv=projected[i], defer_sliding=group_sliding, prepared_heads=heads[i],
                                prepared_relative_mask=masks[i] if masks is not None else None,
                                cached_kv=cached_kv))
    if group_sliding and arow is None:
        from .kernels.sliding_group import attend_many
        from .attention.config import sliding_decode_pc
        results = attend_many(outs, sliding_decode_pc(first.pc, grouped=True), first.ck_sdpa, first.config.scaling,
                              bound=os.getenv("INKLING_GROUP_SLIDING_LIVE_PAGES") == "1")
        outs = [attn.finish_decode_attention(result, qkv[0], bundle, fuse_output)
                for attn, result, qkv, bundle in zip(attentions, results, prepared, active_bundles, strict=True)]
    if fuse_output:
        if arow is not None:
            packed = arow
        else:
            packed = row_io.gather("out_input", outs) if row_io is not None else ttnn.concat(outs, dim=2)
        dtype = ttnn.float32
        rows = None
        if stream is not None and dtype == ttnn.float32:
            from .kernels.dense_stream import row_rows
            rows = stream.out_rows(packed, first.ck,
                                   row_rows(packed.device(), "group_out", len(visits), stream.out.width))
        if rows is not None:
            outs = list(rows)
        else:
            out = first._project_rows(packed, first.weights.wo, dtype)
            outs = (row_io.scatter("out_projected", out, len(visits)) if row_io is not None else
                    [out[:, :, i:i+1, :] for i in range(len(visits))])
    return outs


def _paired_dense(visits, row_io, spans):
    """Read projection weights once for two disjoint verification waves.

    The first input uses the upper pair of faces, the second uses the lower
    pair. Both may be short. Each wave writes the same private KV and history
    as usual. No intermediate is sliced and no sequence crosses a wave.
    """
    from .kernels.dense_stream import row_rows

    if len(spans) != 2:
        raise ValueError("A paired projection needs two attention waves")
    attention = [layer.passes[p].attn for layer, _, _, p, *_ in visits]
    first = attention[0]
    prepared, inputs = [], []
    together = os.getenv("INKLING_GATE_FULL_TILE") == "1" and visits[0][5] is not None
    compact = _projection_tiles(attention, len(visits))
    panels = None
    # A sliding visit consumes normalized inputs only through the dense
    # stream. Global visits still use separate rows for the dynamic taps.
    if (together and os.getenv("INKLING_GATE_PANELS") == "1" and first.config.is_sliding
            and row_io is not None and spans[0] == (0, 16) and os.getenv("INKLING_GROUP_DENSE_STREAM") == "1"
            and first._qb is not None and first._stream() is not None and first._stream().q.k == 2304):
        # Replacing 32x32 projection outputs with one live row frees
        # enough worker memory to keep both gate waves local as well.
        if compact and os.getenv("INKLING_FUSE_GATE_PANELS") == "1" and os.getenv("INKLING_QKV_SRAM") == "1":
            from .kernels.slot_row_transfer import projection_rows

            device = first._stream().q.tensor.device()
            targets = [[projection_rows(device, hi-lo, 2304) for lo, hi in spans] for _ in range(3)]
        else:
            targets = [[row_io.rows(prefix+role, hi-lo, 2304, ttnn.bfloat16)
                        for prefix, (lo, hi) in zip(("upper_", "lower_"), spans)]
                       for role in ("q_input", "k_input", "v_input")]
        if all(t is not None for cols in targets for t in cols):
            panels = targets
    tails = [_tail_panels(first, visits[lo:hi]) for lo, hi in spans] if not together and os.getenv("INKLING_TAIL_QKV") == "1" else []
    if tails and all(wave is not None for wave in tails):
        # Both preceding expert waves already wrote their Q/K/V input panels.
        panels = [[wave[role][0] for wave in tails] for role in range(3)]
        combined = panels
    elif panels is not None:
        combined = grouped_attention_inputs(visits, spans=spans, panels=panels)
    else:
        combined = grouped_attention_inputs(visits, spans=spans) if together else None
    if panels is not None and combined is panels:
        inputs = list(zip(*panels))
    else:
        for i, (lo, hi) in enumerate(spans):
            group = combined[lo:hi] if combined is not None else grouped_attention_inputs(visits[lo:hi])
            if group_stream(first, group) is None:
                raise ValueError("Paired verification needs a dense stream on both waves")
            prepared.append(group)
            inputs.append(_gather_qkv(group, row_io, "upper_" if not i else "lower_"))
    stream = first._stream()
    dev = inputs[0][0].device()
    owned = _projection_outputs(attention, stream, dev, compact)
    projected = stream.qkv_rows(*inputs[0], first.ck, owned, second=inputs[1])
    if projected is None:
        raise ValueError("Paired projection inputs unavailable")
    q, k, v = projected
    from .kernels import attn_waves
    joined = attn_waves.Joined() if attn_waves.enabled() else None
    gated = []
    for i, (lo, hi) in enumerate(spans):
        block = attention[lo:hi]
        contexts = [visit[4] for visit in visits[lo:hi]]
        kv = list(zip(k[lo:hi], v[lo:hi], strict=True))
        # The first wave's scratch must survive the second wave. The second
        # uses a transient gated output whose final consumer follows below.
        io = row_io if not i else None
        if first.config.is_sliding:
            _, _, result, _ = sliding_rows(block, inputs[i][0], q[lo:hi], kv,
                                           [c[:2] for c in contexts], True, io, joined=joined, stream_out=True)
        else:
            result = global_rows(block, prepared[i], q[lo:hi], kv, contexts, True, io, joined=joined, stream_out=True)
        if result is None:
            raise ValueError("Paired projection requires the grouped attention kernel")
        gated.append(result)
    if joined is not None:
        joined.run()
    out = row_rows(dev, "group_out", len(visits), stream.out.width)
    return stream.out_rows(gated[0], first.ck, out, second=gated[1])


def _wide_visit(slots, visits, row_io, spans):
    """Share the weight reads across attention waves, retaining each row's route order."""
    from .layer import prepare_expert_rows, finish_expert_rows
    from .experts.decode import grouped_request_experts, grouped_routing, group_row_formats, router_panel

    states, rows = [], []
    expert = visits[0][0].mlp
    if not all(v[0].mlp is expert for v in visits):
        raise ValueError("Independent layers cannot share an expert projection")
    dense = None
    if os.getenv("INKLING_MTP_WIDE_DENSE") == "1" and len(spans) == 2:
        dense = _paired_dense(visits, row_io, spans)
    deferred = [] if os.getenv("INKLING_GATE_FULL_TILE") == "1" and visits[0][5] is not None else None
    gated_indices = []
    for start, end in spans:
        wave = visits[start:end]
        outs = dense[start:end] if dense is not None else _attention_wave(slots[start:end], wave, row_io)
        before = len(deferred) if deferred is not None else 0
        state = (prepare_expert_rows(wave, outs, deferred=deferred) if deferred is not None
                 else prepare_expert_rows(wave, outs))
        if deferred is not None and len(deferred) > before:
            gated_indices.extend(range(start, end))
        states.append(state)
        rows.extend(state[0])
    panel = None
    if gated_indices:
        from .layer import gate_mlp_rows
        targets = None
        # The direct writer fills a 32-row gate even with a short final
        # wave. The separate gather is faster at 18 and tied at 24.
        if (os.getenv("INKLING_GATE_ROUTER_PANEL") == "1" and 28 <= len(rows) <= 32
                and gated_indices == list(range(len(rows)))):
            from .experts.decode import uses_router_panel
            from .kernels.request_expert_down import panel_memory
            if uses_router_panel(len(rows), 32):
                dst = ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, 32, 2304)), ttnn.bfloat16,
                    ttnn.TILE_LAYOUT, rows[0].device(), panel_memory("input", len(rows)))
                targets = [[dst]]
        gated = gate_mlp_rows([v for wave, _ in deferred for v in wave], [rows[i] for i in gated_indices],
                              units=[u for _, units in deferred for u in units],
                              **({"panels": targets} if targets is not None else {}))
        if targets is not None and gated is targets:
            panel = targets[0][0]
        else:
            for idx, row in zip(gated_indices, gated, strict=True):
                rows[idx] = row
    if panel is None:
        panel = router_panel(rows, 32)
        routes = grouped_routing(expert, rows, panel=panel)
    else:
        from .experts.decode import route_prepared_panel
        routes = route_prepared_panel(expert, panel, len(rows))
        rows = None  # The MLP gate wrote the only input needed for both projections.
    projected = grouped_request_experts(expert, rows, pair_gates=True, routes=routes, group_down=True,
                                        gate_workers=32, f32_rows=group_row_formats(), panel=panel)
    replies = []
    for (start, end), state in zip(spans, states, strict=True):
        follows = [getattr(slot, "follow", None) for slot in slots[start:end]]
        replies.extend(finish_expert_rows(visits[start:end], projected[start:end], state, follows))
    return replies


def _finish_rows(slots, states, spans):
    """Apply the final mix per wave, then the output norm for all rows at once."""
    from .block_attention import mix_request_banks
    from .kernels.rownorm import normalize_many
    out = []
    for lo, hi in spans or ((0, len(slots)),):
        mixers = [slot.final_input for slot in slots[lo:hi]]
        banks, partials = zip(*states[lo:hi])
        rows = mix_request_banks(mixers, banks, partials)
        if rows is None:
            out.extend(mixer(bank, h) for mixer, bank, h in zip(mixers, banks, partials))
        else:
            out.extend(row[0] for row in rows)
    if all(slot.norm.by_rownorm(row) for slot, row in zip(slots, out)):
        return normalize_many(out, [slot.norm._rownorm for slot in slots], ttnn.float32)
    return [slot.norm(row) for slot, row in zip(slots, out)]


def grouped_body(slots, inputs, taps=None, row_io=None, *, spans=None, split_taps=False):
    """Advance each slot one layer at a time. Query and output projections share a device matmul."""
    if spans is not None:
        if ([i for lo, hi in spans for i in range(lo, hi)] != list(range(len(slots)))
                or len(slots) > 32 or any(not 2 <= hi-lo <= 16 for lo, hi in spans)):
            raise ValueError("Wide grouped attention needs disjoint waves of 2..16 rows")
        if any(slots[end-1] is slots[end] for _, end in spans[:-1]):
            raise ValueError("A verification block cannot straddle two attention waves")
    cursors = []
    # INKLING_GROUP_UNIT_ROWS=N (read per call): with at most N rows, each request's messages of a loop pass get
    # their unit rows from one program for the pass (as on the one-request path) instead of a norm program at
    # every visit for all requests.
    unit_rows = len(slots) <= int(os.getenv("INKLING_GROUP_UNIT_ROWS", "0") or 0)
    defer = os.getenv("INKLING_GROUP_OUTER_NORMS") == "1" and 2 <= len(slots) <= 32
    embedded = None
    if os.getenv("INKLING_GROUP_EMBED") == "1":
        from .kernels.embedding_rows import embed_many
        embedded = embed_many(slots, [row[0] for row in inputs])
    for i, (slot, (token, pos, local, table)) in enumerate(zip(slots, inputs)):
        ctx = slot.decode_context(pos, table, local)
        h = slot._embed(token) if embedded is None else embedded[i]
        cursors.append(slot.layer_visits(h, ctx, table, 1, unit_rows=unit_rows, defer_output=defer))
    replies = [None] * len(slots)
    visit_index = 0
    lead = None
    from .kernels.qkv_stage import stage_next
    while True:
        visits, finished = [], []
        for cursor, reply in zip(cursors, replies):
            try:
                visits.append(cursor.send(reply))
            except StopIteration as done:
                finished.append(done.value)
        if finished:
            assert len(finished) == len(slots)
            if defer:
                finished = _finish_rows(slots, finished, spans)
            result = ttnn.concat(finished, dim=2)
            if taps is not None:
                taps.append(result)
            return result
        if any(isinstance(visit, BundleRequest) for visit in visits):
            # INKLING_GROUP_MESSAGE_BUNDLE: every row reached a loop pass's messages (the rows advance in step)
            assert all(isinstance(visit, BundleRequest) for visit in visits)
            if spans is None:
                replies = bundle_rows_many(visits)
            else:
                replies = [row for lo, hi in spans for row in bundle_rows_many(visits[lo:hi])]
            if spans is None and os.getenv("INKLING_JOINT_UNITS") == "1":
                from .block_attention import Messages
                from .group_messages import joint_units
                # One worker per message, two 48-row bundles per wave on P150a.
                grid = slots[0].mesh_device.compute_with_storage_grid_size()
                replies = joint_units(replies, grid.x * grid.y, slots[0].message_units, Messages)
            continue
        if taps is not None and visit_index in (5, 23, 41):
            parts = [v[1] for v in visits]
            taps.append(parts if split_taps else ttnn.concat(parts, dim=2))
        visit_index += 1
        if spans is not None:
            replies = _wide_visit(slots, visits, row_io, spans)
            continue
        from .layer import after_attention_many
        # The visit behind each request's (the model sets it before it hands out a visit): the row chains behind the
        # experts go on into its input mix and norm (layer.expert_tails).
        follows = [getattr(slot, "follow", None) for slot in slots]
        # Only the previous visit can supply this projection. Its head
        # programs may already start filling the following projection.
        with stage_next(follows) as future:
            outs = _attention_wave(slots, visits, row_io, lead=lead)
            lead = future
            replies = after_attention_many(visits, outs, follows=follows)


LISTING_EVERY = 16          # INKLING_STREAM_COMPACT: one prefill chunk in this many is also compared buffer by buffer


def program_count(device):
    """The device's count of built programs (its program cache); None where the build has no such count."""
    try:
        return int(device.num_program_cache_entries())
    except Exception:  # noqa: BLE001
        return None


def describe_buffer(entry):
    kind, address, size = entry
    return f"{kind} {size} B per bank at {address}"


def _corruptible_scope(device):
    """tt-metal's corruptible_allocation_scope where its trace allocation tracker is on; else nothing."""
    import contextlib
    try:
        from ttnn.tools import trace_allocation_tracker
        return trace_allocation_tracker.corruptible_allocation_scope(device)
    except Exception:  # noqa: BLE001  (no tracker in this build)
        return contextlib.nullcontext()


def live_buffers(device):
    """Every device buffer allocated at this moment, as (type, address, bytes per bank); None where the build has no
    buffer report."""
    try:
        from ttnn._ttnn import reports
        return {(str(b.buffer_type), int(b.address), int(b.max_size_per_bank)) for b in reports.get_buffers(device)}
    except Exception:  # noqa: BLE001  (no report: the callers release the traces as before)
        return None


def trace_region(device):
    """(bytes allocated, bytes in the largest free block) of the trace region, None where the build cannot say."""
    try:
        view = ttnn.get_memory_view(device, ttnn.BufferType.TRACE)
        return (view.total_bytes_allocated_per_bank * view.num_banks,
                view.largest_contiguous_bytes_free_per_bank * view.num_banks)
    except Exception:  # noqa: BLE001
        return None


class StreamBatch:
    def __init__(self, model, size):
        self.model = model
        self.slots = [model] + [fork_slot(model) for _ in range(size - 1)]
        self.layout = list(range(size))
        self.row_io = None
        if model.long_context and size >= 2 and os.getenv("INKLING_STREAM_ROW_IO") == "1":   # 2..8 rows a transfer
            from .kernels.slot_row_transfer import SlotRowTransfers
            self.row_io = SlotRowTransfers(model.mesh_device)
        self.inputs = []
        self.traces = {}
        self.prefill_progress = {}
        self.defer_contended_trace = model.long_context and os.getenv("INKLING_DEFER_CONTENDED_TRACE") == "1"
        self.recent_decode = ()
        self.before_prefill = ()
        self.pages = model.args.max_num_blocks
        self.page_table_shadow = ([None] * size if model.long_context and model.pool_global
                                  and os.getenv("INKLING_REUSE_DECODE_MAP") == "1" else None)
        # INKLING_STREAM_COMPACT=1 (long context): the decoding requests always hold the physical slots 0..n-1. When
        # one does not, its state (K and V caches of every visit, convolution histories) and the state of the slot it
        # takes are exchanged on the device (exchange, tt/kernels/page_swap.py), so a step of n requests replays the
        # trace of slots 0..n-1: one capture per count, and the traces of all counts stay live. It implies the next
        # two settings with a trace per count.
        self.compact = model.long_context and os.getenv("INKLING_STREAM_COMPACT") == "1"
        # INKLING_STREAM_KEEP_TRACE=1: the decode traces outlive the prefill chunks of other requests, as long as a
        # chunk leaves no device buffer behind (see start_prefill). INKLING_STREAM_TRACE_SETS: how many traces of
        # different slot sets stay live (1: as before, one).
        self.keep = model.long_context and (os.getenv("INKLING_STREAM_KEEP_TRACE") == "1" or self.compact)
        self.trace_sets = max(1, int(os.getenv("INKLING_STREAM_TRACE_SETS", str(size if self.compact else 1))))
        self.clock = {"listings": 0, "listing_s": 0.0, "exchanges": 0, "exchange_s": 0.0, "steps": 0,
                      "capture_s": 0.0}

    def plan_prefill(self, logical_slots, first_pages, starts, ends):
        """Place continuing chunks on their original physical buffers, including after slot moves.

        With prefix caching disabled, the first scheduler block identifies a live request.
        The scheduler may assign a different logical empty slot on a subsequent prefill step.
        """
        layout = self.layout.copy()
        progress = self.prefill_progress.copy()
        if not (len(logical_slots) == len(first_pages) == len(starts) == len(ends)):
            raise ValueError("A scheduled prefill needs a slot, page and token range for every row")
        if any(i < 0 or i >= len(layout) for i in logical_slots):
            raise ValueError(f"Scheduled prefill has an invalid logical slot: {logical_slots}")
        if len(set(logical_slots)) != len(logical_slots) or len(set(first_pages)) != len(first_pages):
            raise ValueError("Two prefill rows cannot share a slot or first scheduler page")
        for logical, page, start in zip(logical_slots, first_pages, starts):
            if start:
                state = progress.get(page)
                if state is None or state[1] != start:
                    raise ValueError(f"Missing prefill continuation for block {page} at position {start}")
                origin = layout.index(state[0])
                layout[logical], layout[origin] = layout[origin], layout[logical]
        # An admitted request can reuse a cancelled request's first scheduler block.
        # Remove all stale owners of the physical slots this batch will write.
        targets = {layout[i] for i in logical_slots}
        progress = {page: state for page, state in progress.items() if state[0] not in targets}
        for logical, page, end in zip(logical_slots, first_pages, ends):
            progress[page] = (layout[logical], end)
        return layout, progress

    def host_inputs(self, token, pos, page, *, skip_global_map=False):
        if skip_global_map or getattr(self.model, "_private_decode_pages", None) is not None:
            return self.model.prepare_decode_inputs_host(token, pos, skip_global_map=True)
        table = torch.zeros(1, self.pages, dtype=torch.int32)
        n = min(self.pages, page.numel())
        table[0, :n] = page.reshape(-1)[:n]
        return self.model.prepare_decode_inputs_host(token, pos, table)

    def refresh_inputs(self, slot, token, pos, page):
        shadows = getattr(self, "page_table_shadow", None)
        if shadows is not None:
            live = int(pos) // self.model.block_size + 1
            values = page.reshape(-1)
            if live > self.pages or live > values.numel():
                raise ValueError("Decode position has no scheduler-owned global page")
            previous = shadows[slot]
            if previous is not None and len(previous) >= live and torch.equal(previous[:live], values[:live]):
                inputs = self.host_inputs(token, pos, page, skip_global_map=True)
                copy_host_to_device(inputs[:3], self.inputs[slot][:3])
                return
        copy_host_to_device(self.host_inputs(token, pos, page), self.inputs[slot])
        if shadows is not None:
            # vLLM mutates its page-table views in place. Only remember the verified live prefix.
            shadows[slot] = values[:live].clone()

    def body(self, slot_id, inputs):
        token, pos, local, table = inputs
        slot = self.slots[slot_id]
        return slot._body(slot._embed(token), slot.decode_context(pos, table, local), table, 1)

    def warm(self, traced):
        # Only called during server startup. A real prefill resets all history for its slot.
        token = torch.zeros(1, dtype=torch.int32)
        page = torch.zeros(self.pages, dtype=torch.int32)
        if not self.inputs:
            # Warmup must not have several workers writing the same physical tile.
            self.inputs = [copy_host_to_device(self.host_inputs(token, token, page + i if self.model.pool_global else page),
                                               mesh_device=self.model.mesh_device)
                           for i in range(len(self.slots))]
        if getattr(self, "compact", False) and len(self.slots) > 1:
            # The exchange's program, built (and its binaries placed in DRAM) before any trace exists: round 11's
            # allocation tracker found them allocated at the first exchange, between live traces.
            from .kernels import page_swap
            page_swap.warm(self.model.mesh_device)
        for n in range(1, len(self.slots) + 1):
            if not traced or self.model.long_context:
                # Live long-prefill programs must be allocated before capture.
                self._batch_logits(n)
            elif n not in self.traces:
                tid = ttnn.begin_trace_capture(self.model.mesh_device, cq_id=0)
                logits = self._batch_logits(n)
                ttnn.end_trace_capture(self.model.mesh_device, tid, cq_id=0)
                self.traces[n] = tid, logits
        ttnn.synchronize_device(self.model.mesh_device)
        if self.row_io is not None:
            # Each occupancy has now exercised all its layer roles. Never allocate
            # persistent storage during live capture or behind a request trace.
            self.row_io.sealed = True

    def _batch_logits(self, n, physical_ids=None):
        ids = range(n) if physical_ids is None else physical_ids
        if n == 1:
            hidden = self.body(ids[0], self.inputs[ids[0]])
        else:
            hidden = grouped_body([self.slots[i] for i in ids], [self.inputs[i] for i in ids], row_io=self.row_io)
        return self.model._head(hidden, row_major=True)

    def start_prefill(self):
        """Before a prefill chunk. A live decode trace replays into device addresses that its capture used and then
        freed; a buffer that the chunk allocates and keeps may lie there. Without INKLING_STREAM_KEEP_TRACE every
        chunk therefore releases the traces, and the next decode step captures again (0.2 to 0.9 s on the P150).
        With it the traces stay, and end_prefill compares the device's buffers with this list: buffers the chunk
        allocates and frees again are harmless (one command queue, in order), one it keeps releases the traces."""
        if self.defer_contended_trace:
            self.before_prefill = self.recent_decode
        self.before_chunk = None
        if getattr(self, "keep", False) and self.traces:
            self.before_footprint = footprint(self.model.mesh_device)
            self.chunks = getattr(self, "chunks", 0) + 1
            if self.check_by_footprint():
                self.before_chunk = "footprint"
                if self.chunks % LISTING_EVERY:
                    return
            listed = self.listing()
            if listed is not None:
                self.before_chunk = listed if self.before_chunk is None else ("footprint", listed)
                return
            if self.before_chunk is not None:
                return
        self.release_traces()

    def end_prefill(self, physical_slots, failed=False):
        """After a prefill chunk into these physical slots: a trace may not replay over them as idle rows any more
        (padded_key), and a chunk that kept a device buffer, or failed, releases the live traces."""
        self.events = getattr(self, "events", 0) + 1
        marks = getattr(self, "prefilled", None)
        if marks is None:
            marks = self.prefilled = {}
        for slot in physical_slots:
            marks[int(slot)] = self.events
        before, self.before_chunk = getattr(self, "before_chunk", None), None
        if before is None or not self.traces:
            return
        counts = self.trace_counts()
        if before == "footprint" or isinstance(before, tuple):
            # tt/trace_guard.py: a chunk that builds a program (its binaries go to DRAM) or keeps a tensor changes the
            # device's footprint, and a live trace may write where those lie. The buffer list is still compared every
            # LISTING_EVERY chunks; a buffer kept with the footprint unchanged ends the shortcut for this server.
            was, now = getattr(self, "before_footprint", None), footprint(self.model.mesh_device)
            grew = failed or now != was
            listed = before[1] if isinstance(before, tuple) else None
            if listed is not None and not failed:
                after = self.listing()
                kept = None if after is None else after - listed
                if kept and not grew:
                    self.footprint_only = False
                    print(f"[inkling] a prefill chunk kept {len(kept)} device buffers with the same footprint "
                          f"(largest: {describe_buffer(max(kept, key=lambda b: b[2]))}); the chunks are listed "
                          "from now on", flush=True)
                    grew = True
            if grew:
                self.release_traces()
                counts["released"] += 1
                print(f"[inkling] decode traces released after a prefill chunk: "
                      f"{'it failed' if failed else describe(was, now)}", flush=True)
            else:
                counts["kept"] += 1
            return
        after = None if failed else self.listing()
        kept = None if after is None else after - before
        if kept:
            counts["released"] += 1
            sizes = sorted(kept, key=lambda b: -b[2])[:4]
            print(f"[inkling] decode traces released: a prefill chunk kept {len(kept)} device buffers "
                  f"(largest: {', '.join(f'{t} {s} B per bank at {a}' for t, a, s in sizes)})", flush=True)
            self.release_traces()
        elif failed or after is None:
            counts["released"] += 1
            self.release_traces()
        else:
            counts["kept"] += 1

    def trace_counts(self):
        counts = getattr(self, "counts", None)
        if counts is None:
            counts = self.counts = {"kept": 0, "released": 0, "captured": 0, "padded": 0, "replayed": 0}
        return counts

    def check_by_footprint(self):
        """INKLING_STREAM_COMPACT: a chunk is checked by the device's footprint (tt/trace_guard.py, see end_prefill)."""
        return (getattr(self, "compact", False) and getattr(self, "footprint_only", True)
                and getattr(self, "before_footprint", None) is not None)

    def listing(self):
        """live_buffers of the device, its host time counted (it lists every device buffer)."""
        start = time.perf_counter()
        out = live_buffers(self.model.mesh_device)
        clock = getattr(self, "clock", None)
        if clock is not None:
            clock["listings"] += 1
            clock["listing_s"] += time.perf_counter() - start
        return out

    def report(self, every=256):
        """With traces kept or compacted slots: one line per `every` decode steps with what the traces cost."""
        clock = getattr(self, "clock", None)
        if clock is None or not (getattr(self, "keep", False) or getattr(self, "compact", False)):
            return
        clock["steps"] += 1
        if clock["steps"] % every:
            return
        c = self.trace_counts()
        print(f"[inkling] decode traces after {clock['steps']} steps: {c['captured']} captures "
              f"({clock['capture_s']:.1f} s), {c['replayed']} replays, {len(self.traces)} live; prefill chunks: "
              f"{c['kept']} kept them, {c['released']} released them; {clock['exchanges']} slot exchanges "
              f"({1e3 * clock['exchange_s']:.0f} ms); {clock['listings']} buffer listings "
              f"({1e3 * clock['listing_s']:.0f} ms)", flush=True)

    @staticmethod
    def _state(slot):
        """The device tensors that hold a slot's sequence, in a fixed order: the K and V caches of every layer visit,
        then each form of every convolution history (seqstate.convs). None where a form is missing."""
        from . import seqstate
        tensors = []
        for layer in slot.layers:
            for P in layer.passes:
                tensors += list(P.attn.kv_cache)
        for conv in seqstate.convs(slot):
            head = getattr(conv, "head", None)
            tensors += [getattr(conv, "state", None), getattr(head, "state", None)]
        return tensors

    def state_pairs(self, p, q):
        """(tensor of slot p, the same tensor of slot q), each once; tensors the slots share are left out."""
        pairs, seen = [], set()
        for a, b in zip(self._state(self.slots[p]), self._state(self.slots[q])):
            if a is None or b is None:
                if (a is None) != (b is None):
                    raise ValueError(f"slots {p} and {q} hold different state")
                continue
            key = a.buffer_address()
            if key in seen or key == b.buffer_address():
                continue
            seen.add(key)
            pairs.append((a, b))
        return pairs

    def compact_slots(self, layout, active):
        """INKLING_STREAM_COMPACT: move the decoding rows `active` (logical) into physical slots 0..n-1. Each row
        outside them takes the lowest slot inside that no decoding row holds; `layout` changes in place. Returns the
        exchanges made, (from, to)."""
        n = len(active)
        occupied = {layout[i] for i in active}
        moves = list(zip(sorted(p for p in occupied if p >= n), sorted(set(range(n)) - occupied)))
        for src, dst in moves:
            self.exchange(src, dst, layout)
        return moves

    def exchange(self, p, q, layout):
        """INKLING_STREAM_COMPACT: exchange the sequences of physical slots p and q. Their device state trades
        places (page_swap where the tensors lie interleaved in DRAM, else a host copy of the exact bytes), and
        `layout`, the prefill progress and the prefill marks follow, so the request of either slot goes on where
        the other one was."""
        from .kernels import page_swap
        start = time.perf_counter()
        pairs = self.state_pairs(p, q)
        dram = lambda t: (t.memory_config().buffer_type == ttnn.BufferType.DRAM  # noqa: E731
                          and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED)
        page_swap.swap([(a, b) for a, b in pairs if dram(a) and dram(b)])
        for a, b in pairs:
            if not (dram(a) and dram(b)):
                host_a, host_b = ttnn.from_device(a), ttnn.from_device(b)
                ttnn.copy_host_to_device_tensor(host_b, a)
                ttnn.copy_host_to_device_tensor(host_a, b)
        lp, lq = layout.index(p), layout.index(q)
        layout[lp], layout[lq] = q, p
        other = {p: q, q: p}
        self.prefill_progress = {page: (other.get(s, s), end) for page, (s, end) in self.prefill_progress.items()}
        marks = getattr(self, "prefilled", None)
        if marks is not None:
            mp, mq = marks.pop(p, None), marks.pop(q, None)
            if mp is not None:
                marks[q] = mp
            if mq is not None:
                marks[p] = mq
        clock = getattr(self, "clock", None)
        if clock is not None:
            clock["exchanges"] += 1
            clock["exchange_s"] += time.perf_counter() - start

    def continuing_after_prefill(self, layout, active, tables, positions):
        """Detect a survivor across a prefill chunk with its physical slot, page and next position."""
        current = tuple(sorted((layout[i], int(tables[i].reshape(-1)[0]), int(positions.reshape(-1)[i]))
                               for i in active))
        previous = tuple((slot, page, pos - 1) for slot, page, pos in current)
        defer = bool(current) and previous == self.before_prefill
        self.recent_decode, self.before_prefill = current, ()
        return defer

    def padded_key(self, ids):
        """INKLING_STREAM_PAD_TRACE=1: when requests finish, keep replaying the live trace instead of capturing one
        for the smaller set (a capture costs 0.2 to 0.7 s on the P150, several steps). Only while the live trace
        holds every active slot, at least as many active rows as idle ones, and for at most
        INKLING_STREAM_PAD_STEPS (8) steps of one active set; then the set gets its own trace. The idle rows belong
        to slots without a live request: a request that is admitted there prefills first, and every prefill
        releases the trace (start_prefill). None: capture."""
        # An idle global page may already belong to a different request.
        # Never let a wider trace replay stale writes into the shared pool.
        if (getattr(getattr(self, "model", None), "pool_global", False)
                or os.getenv("INKLING_STREAM_PAD_TRACE") != "1" or not self.traces or getattr(self, "compact", False)):
            return None
        if len(self.traces) > 1 and not getattr(self, "keep", False):
            return None
        captured, prefilled = getattr(self, "captured", {}), getattr(self, "prefilled", {})
        # With the traces kept across prefill chunks an idle row may belong to a slot that holds a request which
        # is still prefilling or waiting for its first decode step: that slot was prefilled after the capture.
        fits = [live for live in self.traces
                if isinstance(live, tuple) and set(ids) <= set(live) and 2 * len(ids) >= len(live)
                and all(prefilled.get(s, 0) < captured.get(live, 0) for s in set(live) - set(ids))]
        if not fits:
            return None
        live = min(fits, key=len)
        previous, count = getattr(self, "padded", (None, 0))
        count = count + 1 if previous == ids else 1
        if count > int(os.getenv("INKLING_STREAM_PAD_STEPS", "8")):
            return None
        self.padded = (ids, count)
        return live

    def release_traces(self):
        if self.traces:
            ttnn.synchronize_device(self.model.mesh_device)
            for trace_id, _ in self.traces.values():
                ttnn.release_trace(self.model.mesh_device, trace_id)
            self.traces.clear()

    def capture(self, key, n, ids):
        """Capture the step of these physical slots. Other live traces stay only if the capture kept no device
        buffer but its own output: a kept buffer may lie in their freed addresses."""
        device = self.model.mesh_device
        self.make_room(n)
        others = bool(self.traces)
        compact = getattr(self, "compact", False)
        before = live_buffers(device) if others and not compact else None
        region = trace_region(device) if getattr(self, "keep", False) else None
        start = time.perf_counter()
        # What a capture allocates belongs to the trace (its intermediates and its output): with tt-metal's trace
        # allocation tracking on (TT_METAL_TRACE_ALLOC_TRACKING=1) it is acknowledged as such, as tt-metal's own
        # generator does, so that the tracker reports only what is allocated outside the captures while traces live.
        built = program_count(device)
        with _corruptible_scope(device):
            tid = ttnn.begin_trace_capture(device, cq_id=0)
            logits = self._batch_logits(n, ids)
            ttnn.end_trace_capture(device, tid, cq_id=0)
        if compact and built is not None and program_count(device) != built:
            # A program built inside the capture placed its binaries where this trace's intermediates had been:
            # the trace would overwrite them. Built now, a second capture is clean; the other traces go as well.
            print(f"[inkling] decode trace for slots {ids}: a program was built inside the capture; captured again",
                  flush=True)
            ttnn.release_trace(device, tid)
            del logits
            self.release_traces()
            with _corruptible_scope(device):
                tid = ttnn.begin_trace_capture(device, cq_id=0)
                logits = self._batch_logits(n, ids)
                ttnn.end_trace_capture(device, tid, cq_id=0)
        grown = trace_region(device) if region is not None else None
        if others and not compact:
            after = live_buffers(device)
            kept = None if after is None or before is None else after - before
            if kept is None or len(kept) > 1:
                self.release_traces()
        # With compacted slots the other traces stay: a capture allocates nothing but its own intermediates and
        # its output (every program and constant of slots 0..n-1 was made by the eager warm-up step of that count,
        # and a capture cannot write the device from the host), which its own replay writes before it reads them.
        self.traces[key] = tid, logits
        self.padded = (None, 0)
        self.events = getattr(self, "events", 0) + 1
        self.captured = getattr(self, "captured", {})
        self.captured[key] = self.events
        self.trace_counts()["captured"] += 1
        clock = getattr(self, "clock", None)
        if clock is not None:
            clock["capture_s"] += time.perf_counter() - start
        if grown is not None:
            self.trace_bytes = getattr(self, "trace_bytes", {})
            self.trace_bytes[n] = max(grown[0] - region[0], self.trace_bytes.get(n, 0))
            print(f"[inkling] decode trace for slots {tuple(ids)}: {time.perf_counter() - start:.2f} s, "
                  f"{self.trace_bytes[n] / 1e6:.1f} MB, {len(self.traces)} live, trace region {grown[0] / 1e6:.0f} MB "
                  f"used, {grown[1] / 1e6:.0f} MB in its largest free block", flush=True)

    def release_trace(self, key):
        ttnn.synchronize_device(self.model.mesh_device)
        trace_id, _ = self.traces.pop(key)
        ttnn.release_trace(self.model.mesh_device, trace_id)

    def make_room(self, rows):
        """Before a capture: at most INKLING_STREAM_TRACE_SETS - 1 other traces stay, the least recently replayed
        go first, and so many more as the trace region needs for a trace of this many rows (the size of the last
        one of that size, or 1.25 times the largest one so far)."""
        if not getattr(self, "keep", False) or self.trace_sets <= 1:
            self.release_traces()
            return
        used = getattr(self, "used", {})
        order = sorted(self.traces, key=lambda key: used.get(key, 0))
        while len(order) >= self.trace_sets:
            self.release_trace(order.pop(0))
        sizes = getattr(self, "trace_bytes", {})
        need = sizes.get(rows) or (1.25 * max(sizes.values()) if sizes else None)
        while order:
            free = trace_region(self.model.mesh_device)
            if free is None or need is None or free[1] >= need:
                break
            self.release_trace(order.pop(0))
        if need is None:
            self.release_traces()                  # the first capture of this server: nothing to size it by

    def host_result(self, rows, active):
        """The host logits a step returns, [rows, 1, width]: width is vLLM's vocabulary (`out_width`, set by the
        adapter) with the columns past the model's -inf, or the model's own. Without INKLING_HOST_LOGITS_BUFFER=0
        two kept buffers take turns (a caller may still hold the previous step's), the padding is written once, and
        a row is zeroed only when it stops being active; before, every step allocated and zeroed [rows, 1, V] and
        the adapter padded it into a second new tensor (about 1 ms of host time per step at 8 rows)."""
        V = self.model.V
        width = max(int(getattr(self, "out_width", 0) or 0), V)
        if os.getenv("INKLING_HOST_LOGITS_BUFFER", "1") == "0":
            return torch.zeros((rows, 1, V), dtype=torch.float32)
        buffers = getattr(self, "host_buffers", None)
        if buffers is None or buffers[0].shape != (rows, 1, width):
            buffers = []
            for _ in range(2):
                buffer = torch.zeros((rows, 1, width), dtype=torch.float32)
                buffer[:, :, V:] = float("-inf")
                buffers.append(buffer)
            self.host_buffers, self.host_turn, self.host_dirty = buffers, 0, [set(), set()]
        self.host_turn ^= 1
        buffer, dirty = self.host_buffers[self.host_turn], self.host_dirty[self.host_turn]
        for row in dirty - set(active):
            buffer[row, :, :V] = 0.0
        dirty.clear()
        dirty.update(active)
        return buffer

    def decode(self, tokens, positions, tables, remap, traced):
        from . import seqstate
        layout = self.layout.copy()
        if remap is not None:
            ids = torch.as_tensor(remap).reshape(-1).tolist()
            if sorted(ids) != list(range(len(layout))):
                raise ValueError(f"invalid state slot permutation {ids}")
            layout = [layout[i] for i in ids]
        active = (positions.reshape(-1) >= 0).nonzero().flatten().tolist()
        n = len(active)
        if self.defer_contended_trace:
            # Between chunks a single eager step avoids recording a trace that the
            # very next prefill releases. Consecutive decode steps capture normally.
            if self.continuing_after_prefill(layout, active, tables, positions):
                traced = False
        result = self.host_result(tokens.shape[0], active)
        # Retain the physical order within the active set. Move histories only when
        # the active set no longer occupies the first n slots needed by this trace.
        occupied = {layout[i] for i in active}
        # The compact slot owns its complete KV ring and global cache. Its physical
        # buffers stay in place even when the runner moves the scheduler row, unless INKLING_STREAM_COMPACT moves
        # its whole state (exchange).
        free = [] if self.model.long_context else sorted(set(range(n)) - occupied)
        outside = sorted(i for i in occupied if i >= n)
        for src, dst in zip(outside, free):
            a = seqstate.snapshot(self.slots[src])
            b = seqstate.snapshot(self.slots[dst])
            seqstate.restore(self.slots[src], b)
            seqstate.restore(self.slots[dst], a)
            old_src, old_dst = layout.index(src), layout.index(dst)
            layout[old_src], layout[old_dst] = dst, src
        if getattr(self, "compact", False) and outside:
            self.compact_slots(layout, active)
            self.layout = layout                 # the device state moved: the layout must not fall behind it
        for i in active:
            self.refresh_inputs(layout[i], tokens[i], positions[i], tables[i])
        if n:
            ids = tuple(sorted(layout[i] for i in active))
            rows = ids
            if traced:
                key = ids if self.model.long_context else n
                if self.model.long_context and key not in self.traces:
                    padded = self.padded_key(ids)
                    if padded is not None:
                        # The live trace holds every active slot: replay it. Its other rows decode their
                        # last inputs into slots without a live request; their logits are dropped.
                        key = rows = padded
                        self.trace_counts()["padded"] += 1
                    else:
                        # A trace captured against this set of physical buffers (with
                        # INKLING_STREAM_TRACE_SETS > 1 next to the traces of other sets). Warmup compiled the
                        # programs. An eager dry run here would advance the histories of live requests a second time.
                        self.capture(key, n, ids)
                tid, logits = self.traces[key]
                if self.model.long_context:
                    self.events = getattr(self, "events", 0) + 1
                    self.used = getattr(self, "used", {})
                    self.used[key] = self.events
                    self.trace_counts()["replayed"] += 1
                ttnn.execute_trace(self.model.mesh_device, tid, cq_id=0, blocking=False)
            else:
                logits = self._batch_logits(n, ids)
            host_logits = ttnn.to_torch(logits).reshape(len(rows), 1, -1)
            width = host_logits.shape[-1]
            for i in active:
                result[i, :, :width] = host_logits[rows.index(layout[i])]
        self.layout = layout
        self.report()
        return result, None
