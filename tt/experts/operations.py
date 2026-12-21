# SPDX-License-Identifier: MIT
"""Shared expert operations: the router (fully on device, trace-safe) and Inkling's SwiGLU."""
import ttnn


def route(x_f32, weights, k, route_scale, ck_router):
    """Inkling2LoopTopKRouter on device.
    x_f32: [1,1,S,D] f32. Returns (topi [1,1,S,k] uint32, topv [1,1,S,k] f32 routing weights incl. route_scale).
    HF semantics: top-k SELECTS by (scores + e_score_correction_bias) but the weights are GATHERED from
    scores WITHOUT the bias, normalized over the k selected, times routed_scaling_factor."""
    logits = ttnn.matmul(x_f32, weights.router_weight, compute_kernel_config=ck_router)   # [1,1,S,E]
    scores = ttnn.sigmoid(logits)
    scores_b = ttnn.add(scores, weights.router_bias)
    _, topi = ttnn.topk(scores_b, k, dim=-1)                                             # [1,1,S,k] uint32
    # gather scores at topi via a one-hot matmul (ttnn.gather is unusable in this build)
    topi_f = ttnn.unsqueeze(ttnn.typecast(topi, ttnn.float32), dim=-1)                   # [1,1,S,k,1]
    onehot = ttnn.typecast(ttnn.eq(topi_f, weights.arange), ttnn.float32)                # [1,1,S,k,E]
    topv = ttnn.matmul(onehot, ttnn.unsqueeze(scores, dim=-1), compute_kernel_config=ck_router)   # [1,1,S,k,1]
    topv = ttnn.reshape(topv, (1, 1, x_f32.shape[-2], k))
    ssum = ttnn.sum(topv, dim=-1, keepdim=True)
    topv = ttnn.mul(ttnn.div(topv, ttnn.add(ssum, 1e-20)), route_scale)          # scalar: keeps topv 4-D
    return topi, topv, onehot


def scatter_topv(onehot, topv, S, E):
    """Dense routing weights [1,1,S,E] f32 (zero for unselected experts) for the dense prefill path."""
    ohT = ttnn.permute(onehot, (0, 1, 2, 4, 3))                                          # [1,1,S,E,k]
    contrib = ttnn.matmul(ohT, ttnn.unsqueeze(topv, dim=-1))                             # [1,1,S,E,1]
    return ttnn.reshape(contrib, (1, 1, S, E))


def swiglu(gate, up, gate_softcap, up_softcap, out_dtype):
    """Inkling2LoopSoftcappedSwiGLU in f32: softcap_gate(g) * sigmoid(g) * softcap_up(u); gate/up [.,F] any float dtype.
    Plain typecast -> div -> tanh chain (exact). Two "fusions" were measured and rejected on this build: folding the
    output cast into the last mul (`mul(x, y, dtype=bf16)` on f32 inputs: rel 0.34) and folding the input cast into
    the first mul (`mul(bf16, 0.25, dtype=f32)`: rel 0.75 on the gate arg). `dtype=` on ttnn.mul is only trustworthy
    in the f32 -> bf16 direction (as used by rms_norm_fused / l2_clip)."""
    g = ttnn.typecast(gate, ttnn.float32); u = ttnn.typecast(up, ttnn.float32)
    sg = ttnn.mul(ttnn.tanh(ttnn.div(g, gate_softcap)), gate_softcap)
    su = ttnn.mul(ttnn.tanh(ttnn.div(u, up_softcap)), up_softcap)
    act = ttnn.mul(ttnn.mul(sg, ttnn.sigmoid(g)), su)
    return ttnn.typecast(act, out_dtype)
