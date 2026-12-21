# SPDX-License-Identifier: MIT
"""Model arguments for Inkling-2-Mini built from the HF text_config dict (or an HF PretrainedConfig).
Accepts both the transformers-converted config (derived `layer_types`, `loop_layer_*`, `loop_num_passes`) and the
raw checkpoint config.json (`local_layer_ids`, `loop_config{core_start,core_end,num_passes}`); the converted fields
are derived from the raw ones when absent."""
import os
import types
import ttnn

_TYPE_MAP = {"hybrid_sliding": "sliding_attention", "hybrid": "full_attention"}


def _derive_converted_fields(cfg):
    """Raw checkpoint config -> transformers-converted layout fields (transformers' Inkling2Loop conversion):
    the local (sliding) layers are listed in `local_layer_ids`, every other layer is full attention; the loop
    range/pass count live under `loop_config`; the expert width under `intermediate_size`."""
    if not hasattr(cfg, "layer_types"):
        local = getattr(cfg, "local_layer_ids", None)
        if local is None:   # fallback: full attention closes every attention-residual block
            n_block = int(getattr(cfg, "n_layers_per_attn_res_block", 6))
            local = [i for i in range(int(cfg.num_hidden_layers)) if (i + 1) % n_block != 0]
        cfg.layer_types = ["hybrid_sliding" if i in set(local) else "hybrid" for i in range(int(cfg.num_hidden_layers))]
    loop = getattr(cfg, "loop_config", None)
    if loop is not None:
        loop = loop if isinstance(loop, dict) else vars(loop)
        cfg.loop_layer_index_start = int(loop["core_start"])
        cfg.loop_layer_index_end = int(loop["core_end"])
        cfg.loop_num_passes = int(loop["num_passes"])
    if not hasattr(cfg, "moe_intermediate_size") and hasattr(cfg, "intermediate_size"):
        cfg.moe_intermediate_size = int(cfg.intermediate_size)


class InklingArgs:
    def __init__(self, hf_text_config, mesh_device, max_seq_len=2048, block_size=64, cache_dtype=ttnn.bfloat16,
                 expert_dtype=ttnn.bfloat8_b, max_batch_size=1, instruct=False):
        if isinstance(hf_text_config, types.SimpleNamespace):
            cfg = types.SimpleNamespace(**vars(hf_text_config))                    # copy: never mutate the caller's
        elif hasattr(hf_text_config, "to_dict"):
            cfg = types.SimpleNamespace(**hf_text_config.to_dict())
        else:
            cfg = types.SimpleNamespace(**dict(hf_text_config))
        _derive_converted_fields(cfg)
        lt = list(cfg.layer_types)
        cfg.layer_types = [_TYPE_MAP.get(t, t) for t in lt]
        cfg.rel_extent = int(cfg.rel_extent)
        cfg.sliding_window_size = int(cfg.sliding_window_size)
        cfg.qk_l2_clip_threshold = float(cfg.qk_l2_clip_threshold)
        cfg.rel_l2_clip_threshold = float(cfg.rel_l2_clip_threshold)
        cfg.rms_norm_eps = float(cfg.rms_norm_eps)
        cfg.log_scaling_alpha = float(cfg.log_scaling_alpha)
        cfg.log_scaling_n_floor = float(cfg.log_scaling_n_floor)
        cfg.final_logit_softcapping = float(cfg.final_logit_softcapping)
        cfg.intermediate_dim = getattr(cfg, "moe_intermediate_size", getattr(cfg, "intermediate_size", 1152))
        self.text_config = cfg
        self.mesh_device = mesh_device
        self.max_seq_len = max_seq_len
        self.block_size = block_size
        self.max_num_blocks = max_seq_len // block_size
        self.cache_dtype = cache_dtype
        self.expert_dtype = expert_dtype
        self.global_k_dtype = self.global_v_dtype = cache_dtype
        if os.getenv("INKLING_LONG_CONTEXT") == "1" and os.getenv("INKLING_LONG_PRECISION") == "compact":
            self.expert_dtype = ttnn.bfloat4_b
            self.global_k_dtype, self.global_v_dtype = ttnn.bfloat8_b, ttnn.bfloat4_b
            if os.getenv("INKLING_GLOBAL_KEY_BFP4") == "1":
                self.global_k_dtype = ttnn.bfloat4_b
            if os.getenv("INKLING_GLOBAL_VALUE_BFP8") == "1":
                self.global_v_dtype = ttnn.bfloat8_b
        self.max_batch_size = max_batch_size
        self.instruct = instruct
        self.n_layers = int(cfg.num_hidden_layers)
        self.hidden_size = int(cfg.hidden_size)
        self.vocab_size = int(getattr(cfg, "unpadded_vocab_size", cfg.vocab_size))
        self.loop_start = int(cfg.loop_layer_index_start)
        self.loop_end = int(cfg.loop_layer_index_end)
        self.num_passes = int(cfg.loop_num_passes)
        self.model_name = "Inkling-2-Mini"
        # Prefill lengths the model is compiled/allocated for (eager warmup, before the decode trace exists). Every
        # prompt is right-padded to the next bucket, so no new shape ever appears behind the live trace.
        self.prefill_buckets = sorted({min(b, max_seq_len) for b in (32, 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048)
                                       if b <= max_seq_len} | {max_seq_len})

    def set_long_prefill_buckets(self, chunk_rows, chunk_limit):
        """The long-context profiles' warmed prefill lengths (tt/prefill_buckets.py; INKLING_PREFILL_BUCKETS)."""
        from .prefill_buckets import long_buckets
        self.prefill_buckets = long_buckets(chunk_rows, chunk_limit)
        return self.prefill_buckets

    def prefill_bucket(self, n):
        """Smallest warmed prefill length >= n."""
        for b in self.prefill_buckets:
            if b >= n:
                return b
        raise ValueError(f"Inkling: prompt of {n} tokens exceeds max_seq_len {self.max_seq_len}")

    # tt_transformers-style accessors used by the Generator/vLLM plumbing
    @property
    def n_layers(self):
        return self._n_layers

    @n_layers.setter
    def n_layers(self, v):
        self._n_layers = v
