# SPDX-License-Identifier: MIT
"""Decode (seq_len == 1) expert forward on TT's fused sparse-MoE kernel.

    route on device -> top-k ids (uint16, ROW_MAJOR) + routing weights
    gate_up = ttnn.sparse_matmul(x [1,1,1,D], W_gu [1,E,D,2F], indices=ids)        -> [1,1,1,k,1,2F] (compact)
    act    = softcap4(g) * sigmoid(g) * softcap25(u)                                -> [1,k,1,F] bf16
    down   = ttnn.sparse_matmul(act, W_dn [1,E,F,D], indices=ids, a_sparse, b_sparse) -> [1,k,1,D]
    out    = sum_k topv_k * down_k                                                 -> [1,1,1,D] bf16
Everything stays on device (no host sync) so the step can be trace-captured.
Kernel requirements: HiFi2 compute config is required
(default LoFi doubles the error); DRAM output (L1 overflows on these shapes); the indexed mode needs the
full-width sparsity `[1,1,1,E]` for the down matmul (shape-validated, not read)."""
import os
import ttnn
from .operations import route, swiglu
from ..pool_offer import expert_routes


def indexed_route(x_bf16, weights, config, ck_router):
    k = config.num_experts_per_tok
    from ..kernels.decode_moe import selected
    from ..kernels.rowproj import RowProj
    if os.getenv("INKLING_DECODE_ROUTER_PROJ") == "1" and os.getenv("INKLING_ROUTER_BF16_ROW") == "1":
        # INKLING_ROUTER_BF16_ROW=1: the bf16 row straight into the projection against the float32 weights. The
        # unpacker gives a bf16 value the register value of its float32 copy: the products of the typecast row,
        # without the typecast program.
        if not hasattr(weights,"decode_router_project_bf"):
            weights.decode_router_project_bf = RowProj(x_bf16.device(),2304,128,fp32_inputs=True,bf16_row=True)
        logits = weights.decode_router_project_bf(x_bf16,weights.router_weight)
    elif os.getenv("INKLING_DECODE_ROUTER_PROJ") == "1":
        row = ttnn.typecast(x_bf16,ttnn.float32)
        if not hasattr(weights,"decode_router_project"):
            weights.decode_router_project = RowProj(row.device(),2304,128,fp32_inputs=True)
        logits = weights.decode_router_project(row,weights.router_weight)
    else:
        row = ttnn.typecast(x_bf16,ttnn.float32)
        logits = ttnn.matmul(row,weights.router_weight,compute_kernel_config=ck_router)
    if os.getenv("INKLING_DECODE_ROUTE_TAIL") == "1" and k == 8 and logits.shape[-1] == 128:
        from ..kernels.decode_route import route_row
        return route_row(logits, weights.router_bias, config.route_scale)
    scores = ttnn.sigmoid(logits)
    _, topi = ttnn.topk(ttnn.add(scores,weights.router_bias),k,dim=-1)
    ids, values = selected(scores,topi)
    denominator = ttnn.add(ttnn.sum(values, dim=-1, keepdim=True), 1e-20)
    topv = ttnn.mul(ttnn.div(values, denominator), config.route_scale)
    return ids, topv


def decode_forward(x_bf16, weights, config, program_config, ck_mm, ck_router, f32_rows=False):
    """x_bf16: [1,1,1,D] bf16 TILE. Returns [1,1,1,D] bf16 (HF rounds the MoE output to bf16; the router sees
    the bf16 hidden states in HF too -- keep both, near-tie expert choices depend on it). f32_rows: the caller
    takes float32 rows; where the combine can write them (packed rows), the output is float32 holding the bf16
    values, otherwise bf16 as before."""
    E, F, k = config.num_experts, config.intermediate_size, config.num_experts_per_tok
    if os.getenv("INKLING_DECODE_GATHER") == "1" and E == 128 and k == 8:
        ids, topv = indexed_route(x_bf16, weights, config, ck_router)
    else:
        x_f32 = ttnn.typecast(x_bf16, ttnn.float32)
        topi, topv, _ = route(x_f32, weights, k, config.route_scale, ck_router)                             # [1,1,1,k]
        ids = ttnn.to_layout(ttnn.typecast(topi, ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT)   # [1,1,1,k] uint16 ROW_MAJOR
    out_tile = ttnn.Tile([32, 32])
    burst=getattr(weights,"burst",False)
    if burst:
        from ..kernels.selected_mm import project
        ids=ttnn.reshape(ids,(1,k))
        gu=project(x_bf16,weights.gate_up,ids,shared=True,strip=3,block=6,workers=32,
                   bank_burst=True,grouped_banks=True,nearby=True,dual=True)
    else:
        gu = ttnn.sparse_matmul(
            x_bf16, weights.gate_up, sparsity=weights.sparsity_dummy, indices=ids,
            is_input_a_sparse=False, is_input_b_sparse=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, output_tile=out_tile, dtype=ttnn.bfloat16,
            program_config=program_config.get_decode_gate_up_config(1, 2 * F, k=config.hidden_size),
            compute_kernel_config=ck_mm,
        )                                                                                   # [1,1,1,k,1,2F]
    if os.getenv("INKLING_DECODE_SWIGLU") == "1" and (k,F,config.gate_softcap,config.up_softcap)==(8,1152,4.,25.):
        from ..kernels.expert_activation import activate
        act = activate(ttnn.reshape(gu, (1,k,1,2*F)), decode_slots=k)
    else:
        g, u = ttnn.split(ttnn.reshape(gu, (1, k, 1, 2 * F)), F, dim=-1)                # [1,k,1,F]
        act = swiglu(g, u, config.gate_softcap, config.up_softcap, ttnn.bfloat16)
    if burst:
        down=project(act,weights.down,ids,shared=False,strip=3,block=6,workers=64,
                     bank_burst=True,grouped_banks=True,dual=True)
    else:
        down = ttnn.sparse_matmul(
            act, weights.down, sparsity=weights.sparsity_dummy, indices=ids,
            is_input_a_sparse=True, is_input_b_sparse=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, output_tile=out_tile, dtype=ttnn.bfloat16,
            program_config=program_config.get_decode_down_config(1, config.hidden_size, k=F),
            compute_kernel_config=ck_mm,
        )                                                                                   # [1,k,1,D]
    if os.getenv("INKLING_DECODE_COMBINE") == "1" and k==8 and config.hidden_size%32==0:
        from ..kernels.decode_moe import combine
        return combine(down, topv, config.hidden_size, f32_out=f32_rows)
    out = ttnn.mul(ttnn.typecast(down, ttnn.float32), ttnn.reshape(topv, (1, k, 1, 1)))
    out = ttnn.sum(out, dim=1)                                                          # [1,1,D] (summed dim removed)
    return ttnn.typecast(ttnn.reshape(out, (1, 1, 1, config.hidden_size)), ttnn.bfloat16)   # explicit 4-D, bf16 like HF


def can_pair_experts(mlp):
    c = mlp.config
    return (getattr(mlp.weights, "burst", False) and mlp.weights.weight_dtype == ttnn.bfloat4_b
            and (c.hidden_size, c.intermediate_size, c.num_experts, c.num_experts_per_tok,
                 c.gate_softcap, c.up_softcap) == (2304, 1152, 128, 8, 4., 25.)
            and all(os.getenv("INKLING_DECODE_" + name) == "1"
                                          for name in ("GATHER", "SWIGLU", "COMBINE")))


def group_row_formats():
    """INKLING_GROUP_ROW_FORMATS=1: the several-request path takes the decode rows in the formats the single-request
    path does since decode60 round 9 (INKLING_ROUTER_BF16_ROW, INKLING_COMBINE_F32_ROW): the router reads the bf16
    rows against its float32 weights, and the expert combines write float32 rows of their bf16 sums for the
    convolution behind. Both without typecast programs, with the same values."""
    return os.getenv("INKLING_GROUP_ROW_FORMATS") == "1"


def uses_router_panel(count, gate_workers):
    """Both the split router and the gathered gate/up must use the same panel layout."""
    first = int(os.getenv("INKLING_ROUTER_PANEL_FROM", "0"))
    gather = int(os.getenv("INKLING_EXPERT_MATRIX_FROM", "0"))
    return (gate_workers and 0 < first <= count <= 32 and 0 < gather <= count
            and os.getenv("INKLING_ROUTER_SPLIT_READ") == "1" and group_row_formats())


def router_panel(rows, gate_workers):
    """Gather once for both projections where gate/up already expects a panel."""
    if uses_router_panel(len(rows), gate_workers) and all(row.dtype == ttnn.bfloat16 for row in rows):
        from ..kernels.request_expert_down import _gather_inputs
        return _gather_inputs(rows)
    return None


def route_prepared_panel(mlp, panel, count):
    """Use only the live rows of an interleaved [1,1,32,2304] router / gate-up input."""
    from ..kernels.rowproj import RowProj
    from ..kernels.decode_route import route_panel
    weights = mlp.weights
    if not hasattr(weights, "decode_router_project_bf"):
        weights.decode_router_project_bf = RowProj(panel.device(), 2304, 128, fp32_inputs=True, bf16_row=True)
    logits = weights.decode_router_project_bf.router_panel(panel, weights.router_weight, count)
    return route_panel(logits, count, weights.router_bias, mlp.config.route_scale)


def grouped_routing(mlp, rows, *, panel=None):
    """Route independent requests with the same router weights, retaining each row's top-8 order."""
    from ..kernels.decode_route import route_rows
    from ..kernels.rowproj import RowProj
    from ..kernels.worker_grid import request_groups
    weights = mlp.weights

    def project(projection, x):
        from ..kernels.rowproj import projection_rows
        return [logit for first, end in request_groups(len(x), projection_rows())
                for logit in projection.request_rows(x[first:end], weights.router_weight)]

    if group_row_formats() and all(row.dtype == ttnn.bfloat16 for row in rows):
        if panel is not None:
            return route_prepared_panel(mlp, panel, len(rows))
        if not hasattr(weights, "decode_router_project_bf"):
            weights.decode_router_project_bf = RowProj(rows[0].device(), 2304, 128, fp32_inputs=True, bf16_row=True)
        logits = project(weights.decode_router_project_bf, rows)
        return route_rows(logits, weights.router_bias, mlp.config.route_scale)
    x = [ttnn.typecast(row, ttnn.float32) for row in rows]
    if not hasattr(weights, "decode_router_project"):
        weights.decode_router_project = RowProj(rows[0].device(), 2304, 128, fp32_inputs=True)
    logits = project(weights.decode_router_project, x)
    return route_rows(logits, weights.router_bias, mlp.config.route_scale)


def paired_experts(mlp, rows, *, gate_only=False, routes=None, f32_rows=False):
    """Each slot keeps its router and ordered combine. The matrices run once over the union. f32_rows: the combines
    write float32 rows of their bf16 sums (decode_moe.combine, f32_out)."""
    from ..kernels.expert_activation import activate
    from ..kernels.selected_mm import project

    if routes is None:
        routes = [indexed_route(x, mlp.weights, mlp.config, mlp.ck_router) for x in rows]
    ids = [ttnn.reshape(indices, (1, 8)) for indices, _ in routes]

    def paired(inputs, matrix, shared, workers):
        return project(inputs[0], matrix, ids[0], second_request=(inputs[1], ids[1]),
                       shared=shared, strip=3, block=6, workers=workers, bank_burst=True,
                       grouped_banks=True, nearby=shared, dual=True)

    gate_up = paired(rows, mlp.weights.gate_up, True, 32)
    hidden = [activate(gu, decode_slots=8) for gu in gate_up]
    if gate_only:
        down = [project(h, mlp.weights.down, idx, shared=False, strip=3, block=6, workers=64,
                        bank_burst=True, grouped_banks=True, dual=True) for h, idx in zip(hidden, ids)]
    else:
        down = paired(hidden, mlp.weights.down, False, 64)
    return _combine_rows(down, [gain for _, gain in routes], mlp.config.hidden_size, f32_rows)


def _combine_rows(rows, gains, width, f32_rows):
    """The weighted sums of several requests' experts: one program for all with INKLING_GROUP_EXPERT_COMBINE=1
    (decode_moe.combine_many, read per call), else one per request."""
    from ..kernels.decode_moe import combine, combine_many
    if os.getenv("INKLING_GROUP_EXPERT_COMBINE") == "1" and len(rows) > 1:
        workspace = None
        if (f32_rows and os.getenv("INKLING_KEEP_SUM_ROWS") == "1"
                and 0 < int(os.getenv("INKLING_SUM_MATRIX_FROM","0")) <= len(rows)):
            # Each post-MLP chain consumes these rows before the next visit.
            from ..kernels.dense_stream import row_rows
            workspace = row_rows(rows[0].device(), "expert_sum", len(rows), width)
        return combine_many(rows, gains, width, f32_out=f32_rows, workspace=workspace)
    return [combine(row, gain, width, f32_out=f32_rows) for row, gain in zip(rows, gains)]


def _activated_request_down(gates, weights, ids, *, pairs=False, route_plan=None):
    """Retain the stock activation by default; a packed tile may feed only the matching down reader."""
    from ..kernels import request_expert_down
    from ..kernels.expert_activation import activate

    mode = os.getenv("INKLING_GROUP_EXPERT_ACTIVATION") or "0"
    if mode == "0":
        hidden = [activate(gate, decode_slots=8) for gate in gates]
    elif mode in ("private", "packed"):
        from ..kernels import request_expert_activation
        if mode == "packed":
            count = len(ids)
            quads = pairs and request_expert_down.four_per_tile(count)
            hidden = request_expert_activation.activate(gates, packed=True, pair_count=count if pairs else 0, quads=quads)
            feed = (0 < int(os.getenv("INKLING_DOWN_PIPE_FROM", "0")) <= count
                    <= int(os.getenv("INKLING_DOWN_PIPE_TO", "32")))
            strips = (0 < int(os.getenv("INKLING_DOWN_STRIPS_FROM", "0")) <= count
                      and os.getenv("INKLING_GROUP_EXPERT_COMBINE") == "1"
                      and os.getenv("INKLING_FACE_EXPERT_SUM") == "1")
            # Place down workers close to their assigned DRAM bank just as for gate/up.
            # This only changes ownership of complete experts. Each sum retains its K order.
            layout = int(os.getenv("INKLING_DOWN_LOCAL", "0"))
            if layout not in (0, 32, 64, 96):
                raise ValueError("INKLING_DOWN_LOCAL requires 0, 32, 64 or 96 workers")
            workers = layout or 64
            if feed:
                workers = int(os.getenv("INKLING_DOWN_PIPE_CORES", str(workers)))
            # Four rows share an activation tile. Gather them on the writer
            # without changing the worker map or the weight burst size.
            quad_feed = quads and os.getenv("INKLING_DOWN_QUAD_PIPE") == "1"
            return request_expert_down.project(hidden, weights, ids, packed=True, compact=strips, feed=feed or quad_feed, quads=quads,
                                               nearby=bool(layout), workers=workers,
                                               bursts=int(os.getenv("INKLING_DOWN_PIPE_BURSTS","1")) if feed else 1,
                                               **({"route_plan": route_plan} if route_plan is not None else {}))
        hidden = request_expert_activation.activate(gates, packed=False)
    else:
        raise ValueError("INKLING_GROUP_EXPERT_ACTIVATION must be 0, private or packed")
    return request_expert_down.project(hidden, weights, ids)


def grouped_request_experts(mlp, rows, *, pair_gates, routes=None, group_down=True, gate_workers=0, pair_down=False,
                            f32_rows=False, panel=None):
    """Keep each slot's ordered route and gamma, sharing only its eligible projections. f32_rows as in
    paired_experts."""
    from ..kernels import request_expert_down, selected_mm
    from ..kernels.expert_activation import activate

    if rows is None and (panel is None or routes is None or not uses_router_panel(len(routes), gate_workers)):
        raise ValueError("Panel-only experts need prepared routes and grouped gate/up")
    count = len(routes) if rows is None else len(rows)
    if not 2 <= count <= 32 or (count > 16 and not (gate_workers and group_down)):
        raise ValueError("A wide expert visit requires both grouped projections and at most 32 inputs")
    if routes is None:
        routes = [indexed_route(row, mlp.weights, mlp.config, mlp.ck_router) for row in rows]
    routes = expert_routes(routes)
    ids = [ttnn.reshape(indices, (1, 8)) for indices, _ in routes]
    opts = dict(shared=True, strip=3, block=6, workers=32, bank_burst=True,
                grouped_banks=True, nearby=True, dual=True)
    pairs = False
    plan_args = {}
    if gate_workers:
        pairs = (group_down and os.getenv("INKLING_GROUP_EXPERT_ACTIVATION") == "packed"
                 and 0 < int(os.getenv("INKLING_GATE_PAIRS_FROM","0")) <= count)
        threshold = int(os.getenv("INKLING_EXPERT_MATRIX_FROM","0"))
        # Reuse the wide route table only when gate/up and down already
        # run the matching four-row layout. A narrow gate otherwise has
        # a cheaper local representation.
        mid = (os.getenv("INKLING_REUSE_QUAD_PLAN") == "1" and 8 <= count <= 16
               and request_expert_down.four_per_tile(count) and 0 < threshold <= count)
        if (pairs and (count > 16 or mid) and gate_workers == 32 and os.getenv("INKLING_REUSE_EXPERT_PLAN") == "1"):
            plan_args["route_plan"] = request_expert_down.route_workspace((panel if panel is not None else rows[0]).device())
        gates = request_expert_down.project(rows, mlp.weights.gate_up, ids, shared=True, nearby=True, workers=gate_workers,
                                            gather=0 < threshold <= count, compact=pairs, panel=panel,
                                            bursts=2 if 0 < threshold <= count else 1,
                                            quads=pairs and request_expert_down.four_per_tile(count), **plan_args)
    elif pair_gates:
        gates = []
        for i in range(0, len(rows) - 1, 2):
            gates.extend(selected_mm.project(rows[i], mlp.weights.gate_up, ids[i],
                         second_request=(rows[i+1], ids[i+1]), **opts))
        if len(rows) % 2:
            gates.append(selected_mm.project(rows[-1], mlp.weights.gate_up, ids[-1], **opts))
    else:
        gates = [selected_mm.project(row, mlp.weights.gate_up, indices, **opts)
                 for row, indices in zip(rows, ids)]
    if group_down:
        projected = _activated_request_down(gates, mlp.weights.down, ids, pairs=pairs, **plan_args)
    else:
        hidden = [activate(gate, decode_slots=8) for gate in gates]
        down_opts = dict(opts, shared=False, nearby=False, workers=64)
        if pair_down:
            projected = []
            for i in range(0, len(rows) - 1, 2):
                projected.extend(selected_mm.project(hidden[i], mlp.weights.down, ids[i],
                                 second_request=(hidden[i+1], ids[i+1]), **down_opts))
            if len(rows) % 2:
                projected.append(selected_mm.project(hidden[-1], mlp.weights.down, ids[-1], **down_opts))
        else:
            projected = [selected_mm.project(h, mlp.weights.down, idx, **down_opts) for h, idx in zip(hidden, ids)]
    return _combine_rows(projected, [gamma for _, gamma in routes], mlp.config.hidden_size, f32_rows)
