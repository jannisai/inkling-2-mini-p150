# SPDX-License-Identifier: MIT
"""Self-contained checkpoint loader for Inkling-2-Mini (no transformers needed):
reads the original safetensors, renames keys to the HF layout (map generated once from transformers'
conversion mapping and shipped as ckpt_keymap.json) and dequantizes the NVFP4 experts in torch, exactly as
transformers' Inkling2LoopDequantizeExperts + Interleave ops do:
    W[e] = E2M1(nibbles) * e4m3_scale[block of 16] * (amax[e] / outer_scale_denominator)
    gate_up_proj = deinterleave(W13, dim=1)    (checkpoint stores gate/up rows interleaved; Interleave(dim=1))
    amax/denominator are rounded to bf16 first, as transformers' loader does (bit-exact with the HF reference)
Layers 20-23 store the experts as MXFP8 (F8_E4M3, U8 power-of-two scales per 32); everything else is BF16/F32
and is loaded as is.
Streaming: `iter_layer_state_dicts` yields one layer at a time (~2 GB dequantized experts per layer on host)."""
import json
import os
import torch
from safetensors import safe_open

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
# keys the generated map does not cover (full-attention layer norms)
_EXTRA_RENAMES = {"q_input_norm.weight": "q_input_layernorm.weight", "k_input_norm.weight": "k_input_layernorm.weight",
                  "v_input_norm.weight": "v_input_layernorm.weight"}
_PREFIX = "model.language_model."


def dequant_mxfp8(weight, scale, out_dtype=torch.bfloat16, chunk=8):
    """MXFP8 (layers without amax): weight [E,R,C] F8_E4M3, scale [E,R,C/32] U8 power-of-two exponents:
    W = float(weight) * 2**(scale - 127) per 32-value block."""
    E, R = weight.shape[:2]
    out = torch.empty(E, R, weight.shape[2], dtype=out_dtype)
    for s in range(0, E, chunk):
        sl = slice(s, s + chunk)
        bs = scale[sl].float()                                                        # [e,R,C/32]
        vals = weight[sl].float().view(*bs.shape, 32) * torch.exp2(bs - 127)[..., None]
        out[sl] = vals.reshape(-1, R, weight.shape[2]).to(out_dtype)
    return out


def dequant_nvfp4(weight, scale, amax, denominator, out_dtype=torch.bfloat16, chunk=8, hf_bf16_sources=True):
    """weight [E,R,C/2] U8 (two E2M1 codes per byte, even element in the low nibble), scale [E,R,C/16] F8_E4M3,
    amax [E], denominator [1] -> [E,R,C] out_dtype. Mirrors transformers' Inkling2LoopDequantizeExperts.
    hf_bf16_sources: transformers' loader casts the f32 amax/denominator to the param dtype (bf16) before the
    op; reproducing that makes the result bit-exact with the HF reference (False = exact checkpoint math)."""
    byte = torch.arange(256)
    e2m1 = torch.tensor(E2M1_VALUES)
    byte_to_values = torch.stack((e2m1[byte & 0xF], e2m1[byte >> 4]), dim=-1)            # [256,2]
    E, R = weight.shape[:2]
    C = weight.shape[2] * 2
    out = torch.empty(E, R, C, dtype=out_dtype)
    if hf_bf16_sources:
        amax, denominator = amax.to(out_dtype), denominator.to(out_dtype)
    factor = amax.float() / denominator.float()
    for s in range(0, E, chunk):
        sl = slice(s, s + chunk)
        bs = scale[sl].float()                                                        # [e,R,C/16]
        codes = weight[sl].to(torch.uint8).long()
        vals = byte_to_values[codes].view(*bs.shape, 16) * bs[..., None]
        vals = vals * factor[sl, None, None, None]
        out[sl] = vals.reshape(-1, R, C).to(out_dtype)
    return out


def deinterleave(t, dim=1):
    """transformers Interleave(dim=1) (its "inverse=False" direction deinterleaves): the checkpoint stores the
    gate and up rows interleaved; reshape [E, F, 2, D] -> transpose(1, 2) -> [E, 2F, D] with gate rows first."""
    shape = list(t.shape)
    shape[dim:dim + 1] = [shape[dim] // 2, 2]
    return t.reshape(shape).transpose(dim, dim + 1).reshape(t.shape).contiguous()


def merge_message_queries(queries, kv_queries):
    """[n_loop*2, D] x 2 -> [n_loop, 4, D] with (q, k, v, mlp) = (Q[2l], KV[2l], KV[2l+1], Q[2l+1])."""
    n = queries.shape[0] // 2
    return torch.stack([torch.stack([queries[2 * l], kv_queries[2 * l], kv_queries[2 * l + 1], queries[2 * l + 1]]) for l in range(n)])


class InklingCheckpoint:
    def __init__(self, model_dir, keymap_json=None, unpadded_vocab_size=200058):
        self.model_dir = model_dir
        self.index = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
        self.shards = sorted(set(self.index.values()))
        self._handles = {}
        km = keymap_json or os.path.join(os.path.dirname(__file__), "ckpt_keymap.json")
        self.name_map = json.load(open(km))["name_map"]
        self.unpadded_vocab_size = unpadded_vocab_size

    def _handle(self, key):
        shard = self.index[key]
        if shard not in self._handles:
            self._handles[shard] = safe_open(os.path.join(self.model_dir, shard), framework="pt", device="cpu")
        return self._handles[shard]

    def get(self, orig_key):
        return self._handle(orig_key).get_tensor(orig_key)

    def hf_name(self, orig_key):
        """'model.llm.layers.3.attn_norm.weight' -> 'layers.3.input_layernorm.weight' (no model prefix)."""
        k = self.name_map.get(orig_key)
        if k is None:
            tail = orig_key.replace("model.llm.layers.", "")
            head, _, sub = tail.partition(".")
            sub = _EXTRA_RENAMES.get(sub, sub)
            k = f"{_PREFIX}layers.{head}.{sub}"
        return k[len(_PREFIX):] if k.startswith(_PREFIX) else k

    def _dequant(self, prefix, out_dtype):
        """One expert tensor group: NVFP4 when amax is present (layers 0-19), else MXFP8 (layers 20-23)."""
        weight, scale = self.get(prefix + "_weight"), self.get(prefix + "_weight_scale")
        amax = self.get(prefix + "_weight_amax") if (prefix + "_weight_amax") in self.index else None
        if amax is None:
            return dequant_mxfp8(weight, scale, out_dtype)
        return dequant_nvfp4(weight, scale, amax, self.get(prefix + "_weight_outer_scale_denominator"), out_dtype)

    def expert_tensors(self, L, out_dtype=torch.bfloat16):
        """Dequantized experts of layer L: {'mlp.experts.gate_up_proj': [E,2F,D], 'mlp.experts.down_proj': [E,D,F]}."""
        p = f"model.llm.layers.{L}.mlp.experts."
        return {"mlp.experts.gate_up_proj": deinterleave(self._dequant(p + "w13", out_dtype), dim=1),
                "mlp.experts.down_proj": self._dequant(p + "w2", out_dtype)}

    def shared_state_dict(self):
        """Embedding, final norm, BAR queries (attention/mlp per layer, output, merged message), lm_head."""
        sd = {}
        for orig, hf in self.name_map.items():
            if ".layers." in orig or "mlp.experts" in orig or "controllers" in orig or "cross_pass" in orig or "attn_res.attn_queries" in orig or "attn_res.mlp_queries" in orig:
                continue
            if orig.startswith("model.visual"):
                continue
            t = self.get(orig)
            if orig.endswith("unembed.weight"):
                t = t[: self.unpadded_vocab_size]                                       # Inkling2UnpadVocab
            sd[hf[len(_PREFIX):] if hf.startswith(_PREFIX) else hf] = t
        q = self.get("model.llm.middle_cycle_cross_pass_queries"); kv = self.get("model.llm.middle_cycle_cross_pass_kv_queries")
        sd["message_input.query"] = merge_message_queries(q.float(), kv.float())
        return sd

    def iter_layer_state_dicts(self, layers, out_dtype=torch.bfloat16, *, include_experts=True):
        """Yields {f'layers.{L}.{hf_key}': tensor} for each requested layer (experts dequantized)."""
        for L in layers:
            pre = f"model.llm.layers.{L}."
            sd = {}
            for orig in self.index:
                if not orig.startswith(pre) or ".mlp.experts." in orig:
                    continue
                sd[f"layers.{L}." + self.hf_name(orig)[len(f"layers.{L}."):]] = self.get(orig)
            if include_experts:
                for k, v in self.expert_tensors(L, out_dtype).items():
                    sd[f"layers.{L}.{k}"] = v
            # per-layer BAR queries (index-shifted for the attention input: query i belongs to layer i+1)
            if L >= 1:
                sd[f"layers.{L}.attention_input.query"] = self.get(f"model.llm.attn_res.attn_queries.{L - 1}").float()
            sd[f"layers.{L}.mlp_input.query"] = self.get(f"model.llm.attn_res.mlp_queries.{L}").float()
            yield L, sd
            del sd
