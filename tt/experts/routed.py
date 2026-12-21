"""Routed prefill with original device planning and stock indexed expert projections."""
import os

import ttnn

from ..kernels.routed_prefill import gather_scores, make_plan, move_rows, plan_chunk_size
from .operations import route, scatter_topv, swiglu


def routed_forward(x, weights, config, ck_mm, ck_router, programs, rows_per_block=32):
    tokens, width = (x.shape[-2], x.shape[-1])
    compact = os.getenv("INKLING_COMPACT_ROUTER") == "1"
    if compact:
        ids, contributions = compact_route(x, weights, config, ck_router)
    else:
        ids, contributions = dense_route(x, weights, config, ck_router)
    count = None
    grid = x.device().compute_with_storage_grid_size()
    wants_count = any(int(os.getenv(flag, "0")) >= 200 for flag in
                      ("INKLING_EXPERT_GATE_SCHEDULE", "INKLING_EXPERT_DOWN_SCHEDULE"))
    if (wants_count and compact and rows_per_block == 32 and plan_chunk_size(tokens, grid.x*grid.y)
            and os.getenv("INKLING_PARALLEL_PLAN") == "1" and os.getenv("INKLING_ORIGINAL_EXPERT_MATMUL") == "1"):
        from ..kernels.routed_prefill import buffer
        count = buffer(x.device(), (1,8), ttnn.uint32)
    dest, labels, scales, groups = make_plan(ids, contributions, tokens, rows_per_block, compact=compact, active_count=count)
    if getattr(weights,"burst",False):
        native=(os.getenv("INKLING_ORIGINAL_EXPERT_MATMUL")=="1" and os.getenv("INKLING_FUSED_DUAL")=="1"
                and count is not None and int(os.getenv("INKLING_EXPERT_DOWN_SCHEDULE","0")) in (300,304,312)
                and (config.gate_softcap,config.up_softcap)==(4.,25.))
        if weights.weight_dtype == ttnn.bfloat4_b:
            native = count is not None
        if not native:
            weights=weights.canonical()
    raw = (weights.weight_dtype == ttnn.bfloat4_b and count is not None and
           os.getenv("INKLING_EXPERT_WORKSPACE") == "1" and os.getenv("INKLING_DIRECT_EXPERT_SUM") == "1" and
           os.getenv("INKLING_TILED_EXPERT_PACK") == "1")
    scratch = getattr(weights,"prefill_workspace",None) if raw else None
    if scratch is not None and tuple(scratch.shape)!=(groups*rows_per_block,width):
        scratch=None
    inverse = None
    layout = None
    if weights.weight_dtype == ttnn.bfloat4_b and count is not None and os.getenv("INKLING_ROUTED_INPUT_STREAM") == "1":
        from ..kernels.routed_prefill import source_rows
        inverse = source_rows(dest, tokens, groups * rows_per_block)
        # Each live token is read eight times by each output strip.
        # Distribute the unpadded rows over the compute grid, leaving the
        # expert weights in DRAM. Release the rows before the down launch.
        from .row_storage import expert_layout
        layout = expert_layout(tokens, groups, width, rows_per_block, (grid.x,grid.y),
                               x.device().dram_grid_size().x, getattr(weights, "burst", False), raw)
        options = {"memory_config": ttnn.L1_MEMORY_CONFIG} if layout is not None else {}
        packed = ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, **options), (tokens, width))
        if layout is not None and packed.memory_config() != ttnn.L1_MEMORY_CONFIG:
            raise RuntimeError("Routed prefill expected interleaved L1 input rows")
    else:
        packed = move_rows(x, dest, tokens, groups * rows_per_block, out=scratch)
    if weights.weight_dtype == ttnn.bfloat4_b and count is not None:
        from ..kernels.range_dual import prefetch, project as stream
        gate_strip = int(os.getenv("INKLING_GATE_STRIP", "12"))
        if prefetch(True, tokens if inverse is not None else None):
            gate_strip = min(gate_strip, 12)       # two weight slots of a 24-tile strip do not fit in L1
        hidden = stream(packed, weights.gate_up, labels, strip=gate_strip,
                        penalty=int(os.getenv("INKLING_GATE_CHANGE_COST", "0")),
                        active=count, swiglu=True, sources=inverse, burst=getattr(weights, "burst", False))
        workspace = (scratch if inverse is not None else packed) if raw else None
        if raw and workspace is None:
            workspace = ttnn.allocate_tensor_on_device((groups * rows_per_block, width), ttnn.bfloat16,
                                                       ttnn.TILE_LAYOUT, x.device(), ttnn.DRAM_MEMORY_CONFIG)
        del packed
        direct_rows = os.getenv("INKLING_EXPERT_DOWN_RM") == "1" and os.getenv("INKLING_DIRECT_EXPERT_SUM") == "1"
        # A short prompt fits the whole row-major output in L1. At 4096
        # put alternate rows in L1, at 8192 one in four. Compact the DRAM
        # rows so all eight banks still get traffic. With a 12-tile strip
        # both cases leave room for the down program's circular buffers.
        use_l1 = layout is not None and direct_rows and os.getenv("INKLING_PROMPT_SUM_TILES") in ("1", "long")
        down_strip, stripe = layout if use_l1 else (24, 0)
        local = use_l1 and not stripe
        projected = stream(hidden, weights.down, labels, strip=down_strip,
                           penalty=int(os.getenv("INKLING_DOWN_CHANGE_COST", "0")), active=count,
                           row_major=raw or direct_rows, row_workspace=workspace, burst=getattr(weights, "burst", False),
                           local=local, stripe=stripe)
        del hidden
        if stripe:
            from ..kernels.routed_sum import tiled_sum
            return tiled_sum(projected, dest, scales, tokens, False, stripe=stripe)
    elif os.getenv("INKLING_ORIGINAL_EXPERT_MATMUL") == "1" and rows_per_block == 32 and weights.weight_dtype != ttnn.bfloat4_b:
        projected = original_experts(packed, weights, config, labels, active_count=count)
        del packed
    else:
        projected = indexed_experts(packed, weights, config, labels, groups, rows_per_block, ck_mm, programs)
        del packed
    if os.getenv("INKLING_DIRECT_EXPERT_SUM") == "1":
        from ..kernels.routed_sum import combine
        return combine(projected, dest, scales, tokens, raw_pages=raw)
    ordered = move_rows(projected, dest, tokens, tokens * 8, restore=True)
    del projected
    if os.getenv("INKLING_EXPERT_COMBINE") == "1":
        from ..kernels.expert_combine import combine
        return combine(ordered, scales, tokens, width)
    y = ttnn.reshape(ordered, (8, tokens, width))
    scales = ttnn.to_layout(ttnn.reshape(scales, (8, tokens, 1)), ttnn.TILE_LAYOUT)
    # sum(dim=0) pads an intermediate expert dimension from 8 to 32. Bound its
    # workspace independently of the prompt length and the resident decode trace.
    parts = []
    for start in range(0, tokens, 256):
        end = min(start + 256, tokens)
        values = ttnn.typecast(y[:, start:end, :], ttnn.float32)
        summed = ttnn.sum(ttnn.mul(values, scales[:, start:end, :]), dim=0)
        parts.append(ttnn.reshape(ttnn.typecast(summed, ttnn.bfloat16), (1, 1, end - start, width)))
    return ttnn.concat(parts, dim=2) if len(parts) > 1 else parts[0]


def original_experts(packed, weights, config, labels, active_count=None):
    from ..kernels.routed_projection import project
    if os.getenv("INKLING_FUSED_DUAL") == "1" and (config.gate_softcap, config.up_softcap) == (4., 25.):
        from ..kernels.fused_dual import project as fused_gate_up
        if getattr(weights,"burst",False):
            from ..kernels.range_dual import project as project_down
            schedule=int(os.getenv("INKLING_EXPERT_DOWN_SCHEDULE","300"))
            hidden=fused_gate_up(packed,weights.gate_up,labels,burst=True)
            return project_down(hidden,weights.down,labels,strip=24,active=active_count,penalty=schedule-300,burst=True)
        if active_count is not None and os.getenv("INKLING_PREFILL_LIVE_GATE") == "1":
            from ..kernels.range_dual import project as live_project
            hidden = live_project(packed, weights.gate_up, labels, strip=12, penalty=0, active=active_count, swiglu=True)
        else:
            hidden = fused_gate_up(packed, weights.gate_up, labels)
        return project(hidden, weights.down, labels, active_count=active_count)
    gate_up = project(packed, weights.gate_up, labels,active_count=active_count)
    if os.getenv("INKLING_EXPERT_ACTIVATION") == "1" and (config.gate_softcap, config.up_softcap) == (4., 25.):
        from ..kernels.expert_activation import activate
        hidden = activate(gate_up)
    else:
        gate, up = ttnn.split(gate_up, config.intermediate_size, dim=-1)
        hidden = swiglu(gate, up, config.gate_softcap, config.up_softcap, ttnn.bfloat16)
    return project(hidden, weights.down, labels,active_count=active_count)


def indexed_experts(packed, weights, config, labels, groups, rows_per_block, ck_mm, programs):
    ff = config.intermediate_size
    width = config.hidden_size
    wave = labels.shape[-1]
    wave_rows = wave * rows_per_block
    outputs = []
    for i in range(groups // wave):
        indices = labels[i:i+1, :]
        rows = ttnn.reshape(packed[i*wave_rows:(i+1)*wave_rows, :], (1, wave, rows_per_block, width))
        def project(data, matrix, pc):
            return ttnn.sparse_matmul(data, matrix, sparsity=weights.sparsity_dummy, indices=indices,
                                      is_input_a_sparse=True, is_input_b_sparse=True, dtype=ttnn.bfloat16,
                                      output_tile=ttnn.Tile([32, 32]), program_config=pc, compute_kernel_config=ck_mm)
        gu = project(rows, weights.gate_up, programs.get_decode_gate_up_config(rows_per_block, 2*ff, width))
        gate, up = ttnn.split(gu, ff, dim=-1)
        act = swiglu(gate, up, config.gate_softcap, config.up_softcap, ttnn.bfloat16)
        down = project(act, weights.down, programs.get_decode_down_config(rows_per_block, width, ff))
        outputs.append(ttnn.reshape(down, (wave_rows, width)))
    return ttnn.concat(outputs, dim=0) if len(outputs) > 1 else outputs[0]


def dense_route(x, weights, config, ck_router):
    tokens = x.shape[-2]
    ids, contributions = [], []
    for start in range(0, tokens, 128):
        chunk = x[:, :, start:min(start+128, tokens), :]
        top, values, onehot = route(ttnn.typecast(chunk, ttnn.float32), weights, 8, config.route_scale, ck_router)
        ids.append(top)
        contributions.append(scatter_topv(onehot, values, chunk.shape[-2], 128))
    def join(parts):
        return ttnn.concat(parts, dim=2) if len(parts) > 1 else parts[0]
    return join(ids), join(contributions)

def compact_route(x, weights, config, ck_router):
    tokens = x.shape[-2]
    # A batch of identical 128-row projections matches the dense router's K reduction.
    # One larger M projection changes the router logits on the card.
    if os.getenv("INKLING_RESIDENT_ROUTER") == "1" and tokens >= 128:
        from ..kernels.prefill_router import logits as router_logits
        logits = router_logits(x, weights.router_weight)
    else:
        width = x.shape[-1]
        full = tokens // 128 * 128
        batch = ttnn.reshape(ttnn.typecast(x[:, :, :full, :], ttnn.float32), (1, full // 128, 128, width))
        logits = ttnn.matmul(batch, weights.router_weight, compute_kernel_config=ck_router)
        logits = ttnn.reshape(logits, (1, 1, full, 128))
        if full < tokens:
            tail = ttnn.matmul(ttnn.typecast(x[:, :, full:, :], ttnn.float32), weights.router_weight,
                               compute_kernel_config=ck_router)
            logits = ttnn.concat([logits, tail], dim=2)
    scores = ttnn.sigmoid(logits)
    _, ids = ttnn.topk(ttnn.add(scores, weights.router_bias), 8, dim=-1)
    selected = gather_scores(scores, ids, tokens)
    total = ttnn.sum(selected, dim=-1, keepdim=True)
    values = ttnn.mul(ttnn.div(selected, ttnn.add(total, 1e-20)), config.route_scale)
    return ids, values
