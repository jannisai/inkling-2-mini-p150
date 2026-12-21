# SPDX-License-Identifier: MIT
"""Attention configuration for Inkling-2-Mini (sliding and full-attention layers) and the SDPA program config."""
from dataclasses import dataclass
import ttnn


@dataclass
class AttentionConfig:
    """Per-layer attention configuration (HF text_config fields; sliding vs full via `is_sliding`)."""
    is_sliding: bool
    hidden_size: int = 2304
    num_heads: int = 24                      # both layer types use 24 Q heads, 8 KV heads, head_dim 128
    num_kv_heads: int = 8
    head_dim: int = 128
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    d_rel: int = 16
    rel_extent: int = 1024                  # sliding: == sliding_window; full: config.rel_extent
    sliding_window: int = 1024              # only used when is_sliding
    log_scaling_alpha: float = 0.1          # full attention only
    log_scaling_n_floor: float = 8192.0
    rms_norm_eps: float = 1e-6
    sconv_kernel_size: int = 4
    cache_dtype: ttnn.DataType = ttnn.bfloat16
    weight_dtype: ttnn.DataType = ttnn.bfloat16 if __import__('os').environ.get('INKLING_PROJ_DTYPE', 'bf16') == 'bf16' else ttnn.float32   # projection weights as HF runs them (bf16); f32 = +1.4 GB DRAM, ~25% slower matmuls

    def __post_init__(self):
        self.scaling = self.head_dim ** -0.5
        self.kv_dim = self.num_kv_heads * self.head_dim
        if self.is_sliding:
            self.rel_extent = self.sliding_window


@dataclass
class AttentionProgramConfig:
    decode_q_chunk_size: int = 32
    decode_k_chunk_size: int = 32
    grid: tuple = (8, 8)

    def get_decode_sdpa_config(self):
        return ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(*self.grid),
            q_chunk_size=self.decode_q_chunk_size,
            k_chunk_size=self.decode_k_chunk_size,
            exp_approx_mode=False,
        )


_SLIDING_CONFIGS = {}


def sliding_decode_pc(pc, grouped=False):
    """The program config of the position-bounded sliding attention in decode. INKLING_SLIDING_SDPA_CHUNK: keys per
    step of each worker, 32 (pc's) or 64. INKLING_SLIDING_SDPA_CORES: workers of a single request, 8, 16, 32 or
    64 (1 to 8 per KV head; pc's grid has 64); the grouped launcher places its own workers and takes only the chunk.
    Read per call."""
    import os

    chunk = int(os.getenv("INKLING_SLIDING_SDPA_CHUNK", "0") or 0) or pc.decode_k_chunk_size
    cores = 0 if grouped else int(os.getenv("INKLING_SLIDING_SDPA_CORES", "0") or 0)
    if chunk not in (32, 64):
        raise ValueError("INKLING_SLIDING_SDPA_CHUNK takes 32 or 64 keys (the ring holds 17 pages of 64)")
    if cores not in (0, 8, 16, 32, 64):
        raise ValueError("INKLING_SLIDING_SDPA_CORES takes 8, 16, 32 or 64 workers")
    grid = (8, cores // 8) if cores else pc.grid
    if chunk == pc.decode_k_chunk_size and grid == pc.grid:
        return pc
    key = (id(pc), chunk, grid)
    if key not in _SLIDING_CONFIGS:
        _SLIDING_CONFIGS[key] = (pc, AttentionProgramConfig(decode_q_chunk_size=pc.decode_q_chunk_size,
                                                            decode_k_chunk_size=chunk, grid=grid))
    return _SLIDING_CONFIGS[key][1]
