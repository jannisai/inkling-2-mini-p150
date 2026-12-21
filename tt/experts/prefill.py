# SPDX-License-Identifier: MIT
"""Prefill (seq_len > 1) expert forward: dense over the 128 experts via batched matmul, weighted by the
routing weights (zero for unselected experts), in fixed 128-token row chunks so the transient [E, rows, 2F]
buffers stay small ([E, S, 2F] for all rows at once needs >1 GB from S=384 on and several GB at 2048).
The compact profile uses the routed kernels for supported shapes."""
import os

import ttnn
from .operations import route, scatter_topv, swiglu

CHUNK = 128


def _dense_chunk(x_bf16, weights, config, ck_mm, ck_router, program_config):
    """x_bf16: [1,1,n,D] bf16 TILE -> [1,1,n,D] bf16 (HF rounds the MoE output to bf16)."""
    E, D, F = config.num_experts, config.hidden_size, config.intermediate_size
    n = x_bf16.shape[-2]
    x_f32 = ttnn.typecast(x_bf16, ttnn.float32)
    topi, topv, onehot = route(x_f32, weights, config.num_experts_per_tok, config.route_scale, ck_router)
    w = scatter_topv(onehot, topv, n, E)                                                 # [1,1,n,E] f32
    W_gu = ttnn.reshape(weights.gate_up, (E, D, 2 * F))                                  # 3-D views of the stacks
    W_dn = ttnn.reshape(weights.down, (E, F, D))
    h = ttnn.unsqueeze(ttnn.reshape(x_bf16, (n, D)), dim=0)                              # [1,n,D]
    h = ttnn.expand(h, (E, n, D))                                                        # [E,n,D]
    gu = ttnn.matmul(h, W_gu, program_config=program_config.get_prefill_gate_up_config(n, 2 * F, k=D),
                     compute_kernel_config=ck_mm)                                        # [E,n,2F]
    g, u = ttnn.split(gu, F, dim=-1)
    act = swiglu(g, u, config.gate_softcap, config.up_softcap, ttnn.bfloat16)
    y = ttnn.matmul(act, W_dn, program_config=program_config.get_prefill_down_config(n, D, k=F),
                    compute_kernel_config=ck_mm)                                         # [E,n,D]
    wf = ttnn.unsqueeze(ttnn.permute(ttnn.reshape(w, (n, E)), (1, 0)), dim=-1)           # [E,n,1]
    out = ttnn.sum(ttnn.mul(ttnn.typecast(y, ttnn.float32), wf), dim=0)                  # [n,D]
    return ttnn.reshape(ttnn.typecast(out, ttnn.bfloat16), (1, 1, n, D))


def prefill_forward(x_bf16, weights, config, ck_mm, ck_router, program_config):
    """x_bf16: [1,1,S,D] bf16 TILE. Returns [1,1,S,D] bf16 (row chunks of CHUNK tokens; rows are independent)."""
    S, D = x_bf16.shape[-2], config.hidden_size
    min_rows = 128 if os.getenv("INKLING_SHORT_ROUTED") == "1" else 256
    if (os.getenv("INKLING_ROUTED_PREFILL") == "1" and min_rows <= S <= (16384 if os.getenv("INKLING_WIDE_PREFILL") == "1" else 2048) and S % 32 == 0
            and (config.num_experts, config.num_experts_per_tok, D, config.intermediate_size) == (128, 8, 2304, 1152)
            and (weights.weight_dtype == ttnn.bfloat8_b or
                 (weights.weight_dtype == ttnn.bfloat4_b and os.getenv("INKLING_PARALLEL_PLAN") == "1"
                  and os.getenv("INKLING_ORIGINAL_EXPERT_MATMUL") == "1" and
                  (config.gate_softcap, config.up_softcap) == (4., 25.)))):
        from .routed import routed_forward
        limit = int(os.getenv("INKLING_EXPERT_SEGMENT", "0"))
        if limit and S > limit:
            if limit % 128 or limit < 512:
                raise ValueError("Expert segments require a multiple of 128 rows and at least 512 rows")
            pieces = []
            for first in range(0, S, limit):
                block = x_bf16[:, :, first:min(S, first + limit), :]
                pieces.append(routed_forward(block, weights, config, ck_mm, ck_router, program_config))
            return ttnn.concat(pieces, dim=2)
        return routed_forward(x_bf16, weights, config, ck_mm, ck_router, program_config)
    if getattr(weights,"burst",False):
        weights=weights.canonical()
    if S <= CHUNK:
        return _dense_chunk(x_bf16, weights, config, ck_mm, ck_router, program_config)
    rows = ttnn.reshape(x_bf16, (S, D))
    outs = []
    for c in range(0, S, CHUNK):
        n = min(CHUNK, S - c)
        outs.append(_dense_chunk(ttnn.reshape(rows[c: c + n], (1, 1, n, D)), weights, config, ck_mm, ck_router, program_config))
    return ttnn.concat(outs, dim=2)
