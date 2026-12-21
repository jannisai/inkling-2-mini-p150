# SPDX-License-Identifier: MIT
"""Elementwise building blocks of Inkling's attention, ported from the validated tt_port modules:
L2 clip, (weighted) RMS-norm, exact softmax, and the two causal short convolutions (static depthwise k=4;
dynamic per-token taps for the full-attention layers). Every op is a plain ttnn call (trace-safe);
decode states are updated in place with ttnn.assign(value, destination) so a captured step sees a persistent
buffer (NOTE the argument order: assign(a, b) copies a INTO b; reversed arguments silently do nothing)."""
import copy
import math
import torch
import ttnn
from ..prefill_tail import PrefillTail

_CONST = {}


def const_like(x, value):
    """[1,...,1] f32 tensor holding `value` (cached per shape/device): replaces `x*0 + value`.
    Never evicted: a captured decode trace references these buffers by address (~60 entries in use)."""
    dev = x.device()
    key = (str(getattr(dev, "shape", dev)), tuple(x.shape), value)
    if key not in _CONST:
        _CONST[key] = ttnn.add(ttnn.mul(x, 0.0), value)
    return _CONST[key]


def l2_clip(x, threshold, scale=None, **out):
    """x * min(threshold / (||x||_2 + 1e-6), 1) along the last dim (Inkling2LoopL2Clip); `scale`: the
    ScaledL2Clip per-channel scale applied to x first (as HF does, after the projection).
    **out (dtype=, memory_config=) go to the final mul: lets the caller land the result directly in the dtype and
    (sharded) layout the next kernel wants, instead of a to_memory_config + typecast pair."""
    if scale is not None:
        x = ttnn.mul(x, scale)
    nrm = ttnn.sqrt(ttnn.sum(ttnn.mul(x, x), dim=-1, keepdim=True))
    s = ttnn.minimum(ttnn.div(const_like(nrm, threshold), ttnn.add(nrm, 1e-6)), const_like(nrm, 1.0))
    return ttnn.mul(x, s, **out) if out else ttnn.mul(x, s)


_CK_FUSED = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                             fp32_dest_acc_en=True, packer_l1_acc=True)


import os
# Fused rms_norm is OFF by default: its ~5e-4 relative error is invisible on short prompts but compounds over long
# ones (KL vs HF on a 700-token prompt: 0.0034 exact vs 0.0058-0.0064 fused; identical for bf16/f32 projections and
# both BAR layouts). INKLING_FUSED_NORMS=1 opts in (~10% faster decode, less HF-faithful at long range).
_FUSED = os.environ.get("INKLING_FUSED_NORMS", "0") == "1"


def rms_norm_fused(x, eps, weight=None, out_dtype=None):
    """Norm used wherever bf16 rounding follows (norms feeding the bf16 projections, BAR and gate norms): the exact
    5-op form by default, or ttnn's fused rms_norm (ONE op, ~5e-4 relative off even in f32) with INKLING_FUSED_NORMS=1.
    out_dtype: emit bf16 directly (mul by 1.0 -- the kernel has no dtype parameter)."""
    if weight is None and _rownorm_fits(x):
        norm = _rownorm_unweighted(x, eps)
        if out_dtype == ttnn.bfloat16 and os.getenv("INKLING_DECODE_NORM_PACK") == "1":
            return norm(x, out_dtype=out_dtype)
        y = norm(x)
        return y if out_dtype is None else ttnn.typecast(y, out_dtype)
    if not _FUSED:
        if weight is None:
            y = rms_norm(x, eps)
        else:
            shape = [1] * (len(x.shape) - 1) + [-1]              # the exact path stores the weight 4-D [1,1,1,D]
            y = ttnn.mul(rms_norm(x, eps), ttnn.reshape(weight, shape))
        return y if out_dtype is None else ttnn.typecast(y, out_dtype)
    y = ttnn.rms_norm(x, epsilon=eps, weight=weight, compute_kernel_config=_CK_FUSED)
    return y if out_dtype is None else ttnn.mul(y, 1.0, dtype=out_dtype)


def rms_norm(x, eps, **out):
    """Unweighted RMS-norm along the last dim: x * rsqrt(mean(x^2) + eps) (Inkling2LoopUnweightedRMSNorm).
    5 exact ops (device rsqrt in exact mode is bit-faithful, 4e-8); ttnn's fused rms_norm is ~5e-4 off, not used.
    **out (dtype=, memory_config=) go to the final mul (see l2_clip)."""
    if (os.getenv("INKLING_WIDE_RMS") == "1" and not out and x.shape[-1] == 2304
            and x.shape[-2] % 32 == 0 and x.dtype == ttnn.float32 and x.layout == ttnn.TILE_LAYOUT):
        from ..kernels.wide_rms import normalize
        return normalize(x, eps)
    inv = ttnn.rsqrt(ttnn.add(ttnn.mean(ttnn.mul(x, x), dim=-1, keepdim=True), eps), fast_and_approximate_mode=False)
    return ttnn.mul(x, inv, **out) if out else ttnn.mul(x, inv)


def softmax_lastdim(x):
    """Exact f32 softmax along the last dim (ttnn.softmax's fused kernel has ~1% SFPU-exp error)."""
    mx = ttnn.max(x, dim=-1, keepdim=True)
    e = ttnn.exp(ttnn.sub(x, mx))
    return ttnn.div(e, ttnn.sum(e, dim=-1, keepdim=True))


def matmul_ck(fidelity=ttnn.MathFidelity.HiFi3):
    return ttnn.WormholeComputeKernelConfig(math_fidelity=fidelity, math_approx_mode=False,
                                            fp32_dest_acc_en=True, packer_l1_acc=True)


# Custom rownorm kernel (tt/kernels/rownorm.py): the exact norm of one [1,1,1,D] f32 row as ONE device program.
# INKLING_ROWNORM=0 selects the elementwise implementation.
_ROWNORM = os.environ.get("INKLING_ROWNORM", "1") == "1"


# Custom headrows kernel (tt/kernels/headrows.py): short-conv tap sum + per-head clip/norm + cast + state update as
# a single decode program. The reader handles
# the K/V of sliding layers (static conv), Q and the rel-bias clip. Set INKLING_HEADROWS=0 to use the original ops.
_HEADROWS = os.environ.get("INKLING_HEADROWS", "1") == "1"
# With it, K/V/Q are written straight into the sharded bf16 tensors the cache/attention ops take (no conversion
# op). INKLING_HEADROWS_SHARDED=0 keeps float32 interleaved outputs and the existing conversion ops.
_HEADROWS_SHARDED = os.environ.get("INKLING_HEADROWS_SHARDED", "1") == "1"


def _rownorm_fits(x, D=None):
    """True when x is something tt/kernels/rownorm.py handles: one [1,1,1,D] f32 tile-layout interleaved row, D a
    multiple of 32 and at most 4096. Anything else stays on the ttnn path."""
    if not _ROWNORM or len(x.shape) != 4 or tuple(x.shape)[:3] != (1, 1, 1):
        return False
    d = x.shape[-1]
    return (D is None or d == D) and d % 32 == 0 and d <= 4096 and x.dtype == ttnn.float32 and \
        x.layout == ttnn.TILE_LAYOUT and x.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


_ROWNORM_UNWEIGHTED = {}


def _rownorm_unweighted(x, eps):
    """One unweighted RowNorm per (D, eps). It owns no device tensors, so creating it lazily is trace-safe."""
    key = (x.shape[-1], float(eps))
    if key not in _ROWNORM_UNWEIGHTED:
        from ..kernels.rownorm import RowNorm
        _ROWNORM_UNWEIGHTED[key] = RowNorm(x.device(), key[0], eps)
    return _ROWNORM_UNWEIGHTED[key]


from .. import seqstate as _seqstate  # noqa: E402  per-sequence state: capture at inner positions of a prefill


class RMSNorm:
    """Weighted RMS-norm (Inkling2LoopRMSNorm): x * rsqrt(mean(x^2) + eps) * weight.
    exact=True: always the 5-op form (embedding and final norm, which sit on the f32 residual). Otherwise
    rms_norm_fused, i.e. the 5-op form by default and ttnn's fused op with INKLING_FUSED_NORMS=1.
    With the rownorm kernel on (default; INKLING_ROWNORM=0 disables it) a decode-shaped [1,1,1,D] f32 input uses it (same
    arithmetic as the 5-op form, one program)."""
    def __init__(self, mesh_device, weight, eps=1e-6, exact=False):
        self.eps = eps
        self.exact = exact
        w = weight.float().reshape(-1)
        self.D = w.shape[0]
        self.w = ttnn.as_tensor(w.reshape(1, 1, 1, -1), device=mesh_device, dtype=ttnn.float32,
                                layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        # Built here, not on first use: it puts a dense copy of the weight on the device, and a device tensor first
        # allocated while a trace is being captured is not persistent.
        self.prefill_weight_tile = None
        self.scale_panel = None
        if self.D == 2304 and os.getenv("INKLING_RMS_SCALE_PANEL") == "1":
            from ..kernels.wide_rms import fold_scales
            self.scale_panel = ttnn.as_tensor(fold_scales(w), device=mesh_device, dtype=ttnn.float32,
                                              layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.tail_weight = None                       # the weight cut into worker spans (kernels/row_tail.py)
        self._rownorm = None
        if _ROWNORM and self.D % 32 == 0 and self.D <= 4096:
            from ..kernels.rownorm import RowNorm
            self._rownorm = RowNorm(mesh_device, self.D, eps, weight=w)

    def by_rownorm(self, x, out_dtype=None):
        """Whether __call__(x, out_dtype) runs the rownorm program (kernels/gate_group.py computes the same norm and
        stands in for it only then)."""
        return self._rownorm is not None and _rownorm_fits(x, self.D)

    def attach_tail(self, weight):
        """Give this norm its weight in the layout of the fused row chain. Built by the owner at construction:
        device tensors must exist before a decode trace is captured."""
        from ..kernels.row_tail import Spans
        self.tail_weight = Spans(self.w.device(), weight.float().reshape(1, -1).numpy())

    def __call__(self, x, out_dtype=None):
        if self._rownorm is not None and _rownorm_fits(x, self.D):
            if out_dtype == ttnn.bfloat16 and os.getenv("INKLING_DECODE_NORM_PACK") == "1":
                return self._rownorm(x, out_dtype=out_dtype)
            h = self._rownorm(x)
            return h if out_dtype is None else ttnn.typecast(h, out_dtype)
        if (os.getenv("INKLING_WEIGHTED_PREFILL_NORM") == "1" and self.D==2304 and
                x.shape[-2]>=128 and x.shape[-2]%32==0 and x.dtype==ttnn.float32 and x.layout==ttnn.TILE_LAYOUT):
            from ..kernels.wide_rms import normalize
            if os.getenv("INKLING_RMS_BCAST") in ("row", "both"):
                panel = (self.scale_panel is not None and os.getenv("INKLING_RMS_SCALE_PANEL") == "1"
                         and os.getenv("INKLING_GROUP_RMS") == "1" and
                         (x.shape[-2] <= 4224 or
                          (x.shape[-2] == 8192 and os.getenv("INKLING_RMS_LONG") == "1")))
                return normalize(x, self.eps, out_dtype, weight=self.scale_panel if panel else self.w)
            if self.prefill_weight_tile is None:
                self.prefill_weight_tile = ttnn.repeat(self.w,(1,1,32,1))
            return normalize(x,self.eps,out_dtype,weight=self.prefill_weight_tile)
        if self.exact:
            h = ttnn.mul(rms_norm(x, self.eps), self.w)
            return h if out_dtype is None else ttnn.typecast(h, out_dtype)
        return rms_norm_fused(x, self.eps, weight=self.w, out_dtype=out_dtype)


def _widen_taps(static_weight, k):
    """static conv1d weight [C,1,k] -> [1,1,k,C] with w[:,:,j] = kernel tap j (conv1d flips the kernel)."""
    return static_weight.float().reshape(-1, k).T.contiguous()[None, None]


class ShortConvolution:
    """Static depthwise causal conv, k=4, F32, with residual: out = (sum_j w[k-1-j] x[t-j] + x) / sqrt(k+1).
    Decode (state given, S==1): out = (sum_{j>=1} w[k-1-j] x[t-j] + w[k-1] x[t] + x) / sqrt(k+1) with the
    state [1,1,k-1,C] = x[t-1], x[t-2], ... most recent first; the state buffer is updated in place."""
    def __init__(self, mesh_device, static_weight, layer_num, conv_idx):
        self.mesh_device = mesh_device
        self.layer_num, self.conv_idx = layer_num, conv_idx
        self.k = static_weight.shape[-1]
        self.channels = static_weight.shape[0]
        self.scale = 1.0 / math.sqrt(self.k + 1)
        dram = ttnn.DRAM_MEMORY_CONFIG
        w4 = _widen_taps(static_weight, self.k)                                               # [1,1,k,C]
        self.w = ttnn.as_tensor(w4, device=mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=dram)
        self.w_cur = ttnn.as_tensor(w4[:, :, self.k - 1:self.k, :].contiguous(), device=mesh_device, dtype=ttnn.float32,
                                    layout=ttnn.TILE_LAYOUT, memory_config=dram)               # tap for x[t]
        self.w_state = ttnn.as_tensor(w4[:, :, : self.k - 1, :].flip(2).contiguous(), device=mesh_device, dtype=ttnn.float32,
                                      layout=ttnn.TILE_LAYOUT, memory_config=dram)             # taps for x[t-1], x[t-2], ...
        # decode form with the 1/sqrt(k+1) residual scale folded into the taps (2 ops fewer per step, same math):
        # (sum_j w[j] x[t-j] + x[t]) * scale == sum_j w_s[j] x[t-j] + (w[k-1] + 1) * scale * x[t]
        self.w_state_s = ttnn.as_tensor(w4[:, :, : self.k - 1, :].flip(2).contiguous() * self.scale, device=mesh_device,
                                        dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=dram)
        self.w_cur_s = ttnn.as_tensor((w4[:, :, self.k - 1:self.k, :] + 1.0).contiguous() * self.scale, device=mesh_device,
                                      dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=dram)
        self.state = ttnn.as_tensor(torch.zeros(1, 1, self.k - 1, self.channels), device=mesh_device, dtype=ttnn.float32,
                                    layout=ttnn.TILE_LAYOUT, memory_config=dram)               # persistent decode state
        self._static_weight = static_weight.detach().float().cpu()      # host copy, for the headrows taps
        self._w4 = w4                                                    # host taps [1,1,k,C], for the fused convolution
        self._head_cfg, self.head = None, None
        self.tail_taps = None                                            # the decode taps cut into worker spans (attach_tail)

    def fork(self):
        """Copy sharing the weights but with a fresh state buffer (one per loop pass)."""
        new = copy.copy(self)
        new.state = ttnn.as_tensor(torch.zeros(1, 1, self.k - 1, self.channels), device=self.mesh_device, dtype=ttnn.float32,
                                  layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if self._head_cfg is not None:
            # The input history is mutable. All taps, including those for
            # earlier positions, stay read-only over passes and requests.
            new.head = copy.copy(self.head)
            new.head.state = ttnn.from_torch(
                torch.zeros(tuple(self.head.state.shape), dtype=torch.float32),
                device=self.mesh_device, dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        return new

    def attach_tail(self):
        """Give this conv its decode taps in the layout of the fused row chain (kernels/row_tail.py): row 0 for
        x[t], row j for x[t-j], the residual scale folded in. The same numbers as w_cur_s and w_state_s; forks share
        them. Built at construction: device tensors must exist before a decode trace is captured."""
        from ..kernels.row_tail import Spans
        taps = torch.cat([(self._w4[:, :, self.k - 1:self.k, :] + 1.0).contiguous() * self.scale,
                          self._w4[:, :, : self.k - 1, :].flip(2).contiguous() * self.scale], dim=2)
        self.tail_taps = Spans(self.mesh_device, taps.reshape(self.k, self.channels).numpy())

    def attach_head(self, H, hd, mode, param, out_dtype=None, out_memory_config=None, core=(0, 0)):
        """Give this conv a fused decode program (tt/kernels/headrows.py): conv + per-head clip ("clip", threshold) or
        norm ("rms", eps) + cast, with its own state [1,k-1,H,hd]. Decode then calls `self.head(x)` instead of
        `self(x, True)` and the ops after it; prefill still runs here and hands its state over. Built now, not on
        first use: it allocates device tensors, and those must exist before a decode trace is captured."""
        assert H * hd == self.channels, f"attach_head: {H} x {hd} != {self.channels} channels"
        self._head_cfg = dict(H=H, hd=hd, mode=mode, param=param, out_dtype=out_dtype,
                              out_memory_config=out_memory_config, core=core)
        self.head = self._build_head()

    def _build_head(self):
        from ..kernels.headrows import HeadRows, short_conv_taps
        w_cur, w_state = short_conv_taps(self._static_weight, self.k)
        return HeadRows(self.mesh_device, w=w_cur, w_state=w_state, **self._head_cfg)

    def with_residual(self, x, residual, decode, n_real):
        if (not decode and os.getenv("INKLING_CONV_RESIDUAL")=="1" and
                os.getenv("INKLING_STATIC_CONV_PREFILL")=="1" and self.k==4 and x.shape[-2]>=128
                and x.shape[-2]%32==0 and x.shape[-1]%32==0 and residual.dtype==ttnn.float32):
            return self(x,False,n_real,residual=residual)
        return ttnn.add(residual,self(x,decode,n_real))

    def __call__(self, x, decode, n_real=None, residual=None):
        """x: [1,1,S,C] (the linear output). Returns [1,1,S,C] f32. Prefill leaves the last k-1 inputs in the state;
        n_real < S marks a right-padded prompt (bucketed prefill): the state then comes from the real tokens."""
        history = getattr(n_real, "tail", None) if self.k == 4 and os.getenv("INKLING_STATIC_CONV_PREFILL") == "1" else None
        if not decode and getattr(n_real, "start", 0) and history is None:
            from ..long_context import history_prefix, zero_prefix
            result = self(history_prefix(self, x), False, int(n_real) + 32,
                          residual=zero_prefix(residual) if residual is not None else None)
            return result[:, :, 32:, :]
        # Expert outputs are BF16 on every prompt chunk. Only this
        # convolution (index 3) can recover the saved BF16 source bits
        # from an FP32 state without assuming anything about other layers.
        narrow = (not decode and x.dtype == ttnn.bfloat16 and self.k == 4 and
                  os.getenv("INKLING_SHORT_EXPERT_INPUT") == "1" and
                  os.getenv("INKLING_STATIC_CONV_PREFILL") == "1" and
                  ((isinstance(n_real, PrefillTail) and history is None) or
                   (history is not None and self.conv_idx == 3)) and
                  x.shape[-2] % 32 == 0 and self.channels % 32 == 0)
        xf = x if narrow or x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)
        S = xf.shape[-2]
        C = self.channels
        if decode:
            if tuple(xf.shape) != (1, 1, 1, C):
                raise ValueError(f"ShortConvolution decode expects x [1,1,1,{C}], got {tuple(xf.shape)} (state {tuple(self.state.shape)})")
            if os.getenv("INKLING_DECODE_CONV") == "1" and self.k == 4 and C % 32 == 0:
                from ..kernels.decode_conv import convolve
                return convolve(xf, self.state, self.w_cur_s, self.w_state_s)
            out = ttnn.sum(ttnn.mul(self.state, self.w_state_s), dim=2) + ttnn.mul(xf, self.w_cur_s)   # [1,1,1,C], scale folded
            ttnn.assign(ttnn.concat([xf, self.state[:, :, : self.k - 2, :]], dim=2), self.state)   # in place (value, dest)
            return out
        S0 = S
        if S < self.k:                                       # prompt shorter than the kernel: left-pad with zeros so
            xf = ttnn.concat([ttnn.zeros((1, 1, self.k - S, C), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,   # every lag sees a full window
                                          device=self.mesh_device), xf], dim=2)
            S = self.k
        if os.getenv("INKLING_STATIC_CONV_PREFILL") == "1" and self.k == 4 and S0 % 32 == 0 and C % 32 == 0:
            from ..kernels.prefill_conv import convolve
            out = convolve(xf, self.w, self.scale, residual=residual, history=self.state if history else None)
        else:
            out = None
            for j in range(self.k):                              # out[t] = sum_j w[k-1-j] x[t-j]
                src = xf[:, :, : S - j, :] if j > 0 else xf
                tap = src * self.w[:, :, self.k - 1 - j: self.k - j, :]
                if j > 0:
                    pad = n_real.padding(j, C) if isinstance(n_real, PrefillTail) else ttnn.zeros(
                        (1, 1, j, C), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh_device)
                    tap = ttnn.concat([pad, tap], dim=2)
                out = tap if out is None else out + tap
            out = (out + xf) * self.scale
        if history is not None:
            history.write_state(self, xf)
            return out
        if isinstance(n_real, PrefillTail):
            n_real.write_state(self, xf)
            return out
        # state = last k-1 real inputs, most recent first
        Sr = S if n_real is None else n_real + (self.k - S0 if S0 < self.k else 0)
        cols = [xf[:, :, Sr - 1 - j:Sr - j, :] if Sr - 1 - j >= 0 else
                ttnn.zeros((1, 1, 1, C), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh_device)
                for j in range(self.k - 1)]
        ttnn.assign(ttnn.concat(cols, dim=2), self.state)
        cap = _seqstate.active()                             # the state at inner positions, when a caller asked for it
        if cap is not None and S0 >= self.k:
            cap.take(self, xf, Sr)
        if self.head is not None:                            # decode continues in the fused program's own state
            self.head.load_state(self.state)
        return out[:, :, self.k - S0:, :] if S0 < self.k else out


class DynamicShortConvolution:
    """Full-attention K/V conv: taps[t,c,lag] = static[lag,c] + dyn[t,head(c),lag], dyn = Linear(D->KV*k)(dynamic_input)
    viewed [KV,k]; out[t,c] = (sum_lag x[t-lag,c] taps[t,c,lag] + x[t,c]) / sqrt(2k+1)."""
    def __init__(self, mesh_device, static_weight, weight_proj_weight, layer_num, conv_idx):
        self.mesh_device = mesh_device
        self.layer_num, self.conv_idx = layer_num, conv_idx
        self.k = static_weight.shape[0]
        self.C = static_weight.shape[1]
        self.num_heads, self.hd = weight_proj_weight.shape[0] // self.k, 0
        self.hd = self.C // self.num_heads
        self.D = weight_proj_weight.shape[1]
        self.scale = 1.0 / math.sqrt(2 * self.k + 1)
        self.ck = matmul_ck()
        dram = ttnn.DRAM_MEMORY_CONFIG
        sw = static_weight.float()                                                            # [k,C]
        self.static_all = ttnn.as_tensor(sw.reshape(1, 1, self.k, self.C).contiguous(), device=mesh_device, dtype=ttnn.float32,
                                         layout=ttnn.TILE_LAYOUT, memory_config=dram)
        self.static = [ttnn.as_tensor(sw[j].reshape(1, 1, 1, self.C).contiguous(), device=mesh_device, dtype=ttnn.float32,
                                      layout=ttnn.TILE_LAYOUT, memory_config=dram) for j in range(self.k)]
        self.wp_all = ttnn.as_tensor(weight_proj_weight.float().T.contiguous().reshape(1, 1, self.D, self.num_heads * self.k),
                                     device=mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=dram)
        self.w_dyn = []
        self.state = ttnn.as_tensor(torch.zeros(1, 1, self.k - 1, self.C), device=mesh_device, dtype=ttnn.float32,
                                    layout=ttnn.TILE_LAYOUT, memory_config=dram)
        self._sw, self._wp = static_weight.detach().float().cpu(), weight_proj_weight.detach().float().cpu()   # host copies
        if os.getenv("INKLING_DYNAMIC_CONV_PREFILL") != "1" or (self.k, self.C, self.hd) != (4, 1024, 128):
            self._ensure_lag_weights()
        # INKLING_GLOBAL_TAP_PROJ (read at every decode call): the tap projection as the port's K-split projection
        # on 36 workers, straight from the bf16 row (tt/kernels/rowproj.py), in place of a typecast and a one-core
        # matmul. The same products (bf16 operands, float32 accumulate) in another order. Only when the weight is
        # exactly representable in bf16; the copy is 147 KB.
        self.tap_proj = self.tap_weight = None
        taps = weight_proj_weight.float().T.contiguous()                                       # [D, KV*k]
        from ..kernels.rowproj import supported
        if (os.getenv("INKLING_ROWPROJ", "1") == "1" and supported(mesh_device, self.D, self.num_heads * self.k)
                and torch.equal(taps, taps.bfloat16().float())):
            from ..kernels.rowproj import get
            self.tap_proj = get(mesh_device, self.D, self.num_heads * self.k)
            self.tap_weight = ttnn.as_tensor(taps.bfloat16().reshape(1, 1, self.D, self.num_heads * self.k), device=mesh_device,
                                             dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram)

    def _ensure_lag_weights(self):
        # The tiled prefill and both decode paths use the compact projection.
        # All forks share this list, even if an odd shape needs the fallback.
        if self.w_dyn:
            return
        wp = self._wp.reshape(self.num_heads, self.k, -1)
        expanded = []
        for lag in range(self.k):
            weight = wp[:, lag, :].repeat_interleave(self.hd, dim=0).T.contiguous()
            expanded.append(ttnn.as_tensor(weight.reshape(1, 1, self.D, self.C), device=self.mesh_device,
                                           dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                           memory_config=ttnn.DRAM_MEMORY_CONFIG))
        self.w_dyn.extend(expanded)

    def fork(self):
        new = copy.copy(self)
        new.state = ttnn.as_tensor(torch.zeros(1, 1, self.k - 1, self.C), device=self.mesh_device, dtype=ttnn.float32,
                                  layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return new

    def __call__(self, x, dynamic_input, decode, n_real=None):
        """x: [1,1,S,C] (linear output), dynamic_input: [1,1,S,D]. Returns [1,1,S,C] f32.
        n_real < S marks a right-padded prompt: the state is taken from the real tokens."""
        S = x.shape[-2]
        history = getattr(n_real, "tail", None) if (self.k, self.C, self.hd) == (4, 1024, 128) and os.getenv("INKLING_DYNAMIC_CONV_PREFILL") == "1" else None
        if not decode and getattr(n_real, "start", 0) and history is None:
            from ..long_context import history_prefix, zero_prefix
            result = self(history_prefix(self, x), zero_prefix(dynamic_input), False, int(n_real) + 32)
            return result[:, :, 32:, :]
        xf = x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)
        C, k = self.C, self.k
        project_taps = (decode and self.tap_proj is not None and os.getenv("INKLING_GLOBAL_TAP_PROJ") == "1"
                        and self.tap_proj.fits(dynamic_input, self.tap_weight))
        df = None
        if not project_taps:
            df = dynamic_input if dynamic_input.dtype == ttnn.float32 else ttnn.typecast(dynamic_input, ttnn.float32)
        if decode:
            if project_taps:
                dyn = self.tap_proj(dynamic_input, self.tap_weight)                            # [1,1,1,KV*k] f32
            else:
                dyn = ttnn.matmul(df, self.wp_all, compute_kernel_config=self.ck)               # [1,1,1,KV*k]
            if (os.getenv("INKLING_DECODE_DYNAMIC_TAPS") == "1" and (self.k, self.hd, C) == (4, 128, 1024)):
                from ..kernels.decode_conv import dynamic
                return dynamic(xf, self.state, self.static_all, dyn, self.scale)
            dyn = ttnn.reshape(ttnn.permute(ttnn.reshape(dyn, (self.num_heads, k)), (1, 0)), (k, self.num_heads, 1))
            dyn = ttnn.reshape(ttnn.repeat(dyn, (1, 1, self.hd)), (1, 1, k, C))                # [1,1,k,C]
            w_all = ttnn.add(self.static_all, dyn)
            src_all = ttnn.concat([xf, self.state], dim=2)                                    # x[t], x[t-1], ...
            acc = ttnn.sum(ttnn.mul(src_all, w_all), dim=2)                                   # [1,1,1,C]
            ttnn.assign(ttnn.concat([xf, self.state[:, :, : k - 2, :]], dim=2), self.state)
            return (acc + xf) * self.scale
        S0 = S
        if S < k:                                            # prompt shorter than the kernel: left-pad with zeros so
            zeros = ttnn.zeros((1, 1, k - S, C), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh_device)
            xf = ttnn.concat([zeros, xf], dim=2)
            df = ttnn.concat([ttnn.zeros((1, 1, k - S, self.D), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                         device=self.mesh_device), df], dim=2)
            S = k
        if os.getenv("INKLING_DYNAMIC_CONV_PREFILL") == "1" and S0%32 == 0 and (self.k,self.C,self.hd)==(4,1024,128):
            from ..kernels.prefill_conv import convolve
            dyn = ttnn.matmul(df,self.wp_all,compute_kernel_config=self.ck,dtype=ttnn.float32)
            out = convolve(xf,self.static_all,self.scale,dyn,history=self.state if history else None)
        else:
            self._ensure_lag_weights()
            acc = None
            for lag in range(k):
                w = ttnn.add(self.static[lag], ttnn.matmul(df, self.w_dyn[lag], compute_kernel_config=self.ck))   # [1,1,S,C]
                src = xf[:, :, : S - lag, :] if lag > 0 else xf
                w = w[:, :, lag:, :] if lag > 0 else w
                tap = ttnn.mul(src, w)
                if lag > 0:
                    pad = n_real.padding(lag, C) if isinstance(n_real, PrefillTail) else ttnn.zeros(
                        (1, 1, lag, C), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh_device)
                    tap = ttnn.concat([pad, tap], dim=2)
                acc = tap if acc is None else ttnn.add(acc, tap)
            out = (acc + xf) * self.scale
        if history is not None:
            history.write_state(self, xf)
            return out
        if isinstance(n_real, PrefillTail):
            n_real.write_state(self, xf)
            return out
        Sr = S if n_real is None else n_real + (k - S0 if S0 < k else 0)
        cols = [xf[:, :, Sr - 1 - j:Sr - j, :] if Sr - 1 - j >= 0 else
                ttnn.zeros((1, 1, 1, C), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh_device)
                for j in range(k - 1)]
        ttnn.assign(ttnn.concat(cols, dim=2), self.state)
        cap = _seqstate.active()                             # the state at inner positions, when a caller asked for it
        if cap is not None and S0 >= k:
            cap.take(self, xf, Sr)
        return out[:, :, k - S0:, :] if S0 < k else out
