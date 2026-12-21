# SPDX-License-Identifier: MIT
"""Attention weights for one Inkling layer from HF-named tensors (prefix `self_attn` or a layer dict):
    q_proj.linear.weight [H*hd, D] (* q_proj.norm.scale [H,hd], folded), k_proj.linear.weight [KV*hd, D],
    v_proj.linear.weight, o_proj.gate_proj.weight [H*hd, D], o_proj.linear.weight [D, H*hd], sink_proj.weight [H, D],
    relative_position_bias.linear.weight [H*d_rel, D] (* norm.scale folded), relative_position_bias.proj [d_rel, E],
    K/V short convs: static conv1d.weight [C,1,k] (sliding) or static_weight [k,C] + weight_proj.weight [KV*k, D] (full).
Projection weights are bf16 on device (as HF runs them; `weight_dtype`), stored transposed [1,1,in,out] for x @ W."""
import copy
import os
import torch
import ttnn
from .config import AttentionConfig
from .operations import ShortConvolution, DynamicShortConvolution
from .. import rowprog as _rowprog


class QBundle:
    """Column layout of the fused Q-side weight (INKLING_QBUNDLE): [Q | gate | rel | sink | zero pad], as
    (first column, width) per part. Every part starts on a tile boundary, so a consumer addresses it by tile."""

    def __init__(self, H, hd, d_rel):
        self.q = (0, H * hd)
        self.gate = (H * hd, H * hd)
        self.rel = (2 * H * hd, H * d_rel)
        self.sink = (2 * H * hd + H * d_rel, H)
        self.width = ((self.sink[0] + H + 31) // 32) * 32

    @staticmethod
    def fits(H, hd, d_rel):
        return (H * hd) % 32 == 0 and (H * d_rel) % 32 == 0 and 1 <= H <= 32

    def tile(self, part):
        return getattr(self, part)[0] // 32


def _cache(path, name):
    if path is None:
        return None
    os.makedirs(path, exist_ok=True)
    return os.path.join(path, name)


class AttentionWeights:
    def __init__(self, mesh_device, state_dict, prefix, config: AttentionConfig, layer_num,
                 tensor_cache_path=None):
        self.config = config
        p = f"{prefix}." if prefix else ""
        sd = lambda name: state_dict[p + name].float()
        D, H, KV, hd = config.hidden_size, config.num_heads, config.num_kv_heads, config.head_dim
        dram = ttnn.DRAM_MEMORY_CONFIG

        def dev_w(t, name, dtype=None):   # [out, in] -> [1,1,in,out] for x @ W
            dtype = config.weight_dtype if dtype is None else dtype
            return ttnn.as_tensor(t.T.contiguous().reshape(1, 1, t.shape[1], t.shape[0]), device=mesh_device,
                                  dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=dram,
                                  cache_file_name=_cache(tensor_cache_path, f"{name}_{dtype.name}"))
        # The ScaledL2Clip scales multiply the PROJECTION OUTPUT elementwise in HF (after its bf16 matmul). Folding
        # them into the weights is exact in f32 but costs 0.4% per weight once the weights are bf16 (measured: KL x7
        # on one prompt), so the weights stay the checkpoint's bf16 values and the scales are applied to the output.
        def dev_vec(t, name):   # per-output-channel f32 scale, [1,1,1,N] for broadcasting over [.,.,S,N]
            return ttnn.as_tensor(t.float().reshape(1, 1, 1, -1), device=mesh_device, dtype=ttnn.float32,
                                  layout=ttnn.TILE_LAYOUT, memory_config=dram, cache_file_name=_cache(tensor_cache_path, name))
        # INKLING_QBUNDLE: the four projections of the query input as one weight [1,1,D, Q | gate | rel | sink | pad]
        # (same bf16 values, concatenated along the output dim; x @ W_bundle holds the four results side by side).
        # It replaces wq / w_gate / w_rel / w_sink: there is no DRAM for a second copy.
        self.qb, self.w_qb = None, None
        bundle_enabled = _rowprog.qbundle() and QBundle.fits(H, hd, config.d_rel)
        q_bfp8 = os.getenv("INKLING_Q_BUNDLE_BFP8") == "1"
        if q_bfp8 and not bundle_enabled:
            raise ValueError("BFP8 Q bundle needs the bundled attention projection")
        if bundle_enabled:
            self.qb = QBundle(H, hd, config.d_rel)
            parts = [sd("q_proj.linear.weight"), sd("o_proj.gate_proj.weight"),
                     sd("relative_position_bias.linear.weight"), sd("sink_proj.weight")]            # each [out_i, D]
            rows = sum(t.shape[0] for t in parts)
            assert [t.shape[0] for t in parts] == [self.qb.q[1], self.qb.gate[1], self.qb.rel[1], self.qb.sink[1]]
            pad = torch.zeros(self.qb.width - rows, D)
            bundle = torch.cat(parts + [pad], dim=0)                                               # [W, D]
            self.w_qb = dev_w(bundle, f"{prefix}_wqb", ttnn.bfloat8_b if q_bfp8 else None)
            self.wq = self.w_gate = self.w_sink = self.w_rel = None
        else:
            self.wq = dev_w(sd("q_proj.linear.weight"), f"{prefix}_wq")                  # [1,1,D,H*hd] (bf16 = checkpoint)
            self.w_gate = dev_w(sd("o_proj.gate_proj.weight"), f"{prefix}_wgate")        # [1,1,D,H*hd]
            self.w_sink = dev_w(sd("sink_proj.weight"), f"{prefix}_wsink")               # [1,1,D,H] (raw; /scale on the output)
            self.w_rel = dev_w(sd("relative_position_bias.linear.weight"), f"{prefix}_wrel")  # [1,1,D,H*d_rel]
        self.q_scale = dev_vec(sd("q_proj.norm.scale"), f"{prefix}_qscale")
        self.wk = dev_w(sd("k_proj.linear.weight"), f"{prefix}_wk")                      # [1,1,D,KV*hd]
        self.wv = dev_w(sd("v_proj.linear.weight"), f"{prefix}_wv")
        # Only the first sliding pass shares one normalized input between K and V.
        # Keep the two individual projections for later passes and fallback paths.
        self.wkv_prompt = None
        if (config.is_sliding and D == 2304 and KV == 8 and hd == 128
                and config.weight_dtype == ttnn.bfloat16 and os.getenv("INKLING_SLIDING_KV_JOIN") == "1"):
            self.wkv_prompt = dev_w(torch.cat((sd("k_proj.linear.weight"), sd("v_proj.linear.weight"))),
                                    f"{prefix}_wkv_prompt")
        self.wo = dev_w(sd("o_proj.linear.weight"), f"{prefix}_wo",
                        ttnn.bfloat8_b if os.getenv("INKLING_ATTENTION_OUT_BFP8") == "1" else None)
        # INKLING_DENSE_STREAM (tt/kernels/dense_stream.py): second copies of the four projections for a decode row,
        # block float by default, in the layout whose tiles a worker reads from one DRAM bank in bursts. One program
        # per visit computes the Q bundle, K and V; the output projection is a second one. Prefill keeps the
        # canonical weights above, so this costs DRAM: 29 MB per layer in bfp8.
        self.stream = self.stream_sets = None                   # the first format set; all sets by name
        if os.getenv("INKLING_DENSE_STREAM") == "1":
            from ..kernels.dense_stream import AttentionStream
            if not bundle_enabled:
                raise ValueError("INKLING_DENSE_STREAM needs the bundled attention projection (INKLING_QBUNDLE)")
            self.stream_sets = AttentionStream.build_sets(
                mesh_device, bundle, sd("k_proj.linear.weight"), sd("v_proj.linear.weight"), sd("o_proj.linear.weight"),
                cache=lambda name: _cache(tensor_cache_path, f"{prefix}_{name}"), layer_num=layer_num)
            self.stream = next(iter(self.stream_sets.values()))
        self.rel_scale = dev_vec(sd("relative_position_bias.norm.scale"), f"{prefix}_relscale")   # [1,1,1,H*d_rel]
        self.rel_proj = ttnn.as_tensor(sd("relative_position_bias.proj").contiguous(), device=mesh_device, dtype=ttnn.float32,
                                       layout=ttnn.TILE_LAYOUT, memory_config=dram,
                                       cache_file_name=_cache(tensor_cache_path, f"{prefix}_relproj"))   # [d_rel, E]
        self.prefill_lifted_weights = None
        if os.getenv("INKLING_LIFTED_BAND") == "1":
            from ..kernels.band_sdpa.lifted import weights as lifted_weights
            self.prefill_lifted_weights = lifted_weights(mesh_device, sd("relative_position_bias.proj").float(),
                                                         config.sliding_window if config.is_sliding else 0)
        # INKLING_RELBIAS (tt/kernels/relbias.py): the same table with reversed columns, for the program that writes
        # the decode mask (float32, or bf16 with INKLING_RELBIAS_HEADS=bf16 and only when the bf16 copy holds the
        # same numbers). Only for shapes the kernel takes.
        self.rel_table = None
        if _rowprog.relbias():
            from ..kernels import relbias as _relbias
            proj, form = sd("relative_position_bias.proj"), _rowprog.relbias_heads()
            if _relbias.supported(mesh_device, H, config.d_rel, config.rel_extent, 32, 1.0 / config.scaling, proj=proj, heads=form):
                self.rel_table = _relbias.table_tensor(mesh_device, proj, form)           # [1,1,16,E]
            else:
                _rowprog.relbias_unused(f"{H} heads, d_rel {config.d_rel}, extent {config.rel_extent}, form {form}: a shape or "
                                        "table the kernel does not take")
        # The fused sliding attention of a decode row (tt/kernels/attn_row.py, INKLING_ATTN_ROW) and the fused full
        # attention of a grouped step's rows (tt/kernels/attn_full.py, INKLING_GROUP_GLOBAL_ATTN): the same table,
        # reversed and divided by the attention scale (float32, 128 KB per layer), and its 32 column shifts (4.3 MB
        # per layer), which the programs take per call with INKLING_ATTN_TABLE_SHIFTS=1 (attn_row.layer_table).
        self.attn_row_table = self.attn_row_shifts = None
        if config.rel_extent == 1024 and config.d_rel == 16 and os.getenv("INKLING_LONG_CONTEXT") == "1":
            from ..kernels import attn_row
            proj = sd("relative_position_bias.proj")
            self.attn_row_table = attn_row.table_tensor(mesh_device, proj, config.scaling)
            self.attn_row_shifts = attn_row.shifted_table_tensor(mesh_device, proj, config.scaling)
        # decode constants: distance index table for the rel-bias one-hot (positions 0..S_tot-1)
        self.C, self.kv_dim = KV * hd, KV * hd
        if config.is_sliding:
            self.k_conv = ShortConvolution(mesh_device, sd("k_proj.sconv.conv1d.weight"), layer_num, 0)
            self.v_conv = ShortConvolution(mesh_device, sd("v_proj.sconv.conv1d.weight"), layer_num, 1)
        else:
            self.k_conv = DynamicShortConvolution(mesh_device, sd("k_proj.sconv.static_weight"), sd("k_proj.sconv.weight_proj.weight"), layer_num, 0)
            self.v_conv = DynamicShortConvolution(mesh_device, sd("v_proj.sconv.static_weight"), sd("v_proj.sconv.weight_proj.weight"), layer_num, 1)

    def fork(self):
        """Same weight tensors, fresh conv-state buffers (loop passes keep separate conv histories)."""
        new = copy.copy(self)
        new.k_conv = self.k_conv.fork()
        new.v_conv = self.v_conv.fork()
        return new
