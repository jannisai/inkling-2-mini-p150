# SPDX-License-Identifier: MIT
"""Expert configuration for Inkling-2-Mini's MoE (128 routed experts, top-8), with the
program-config builder for ttnn.sparse_matmul (pattern from models/demos/gpt_oss/tt/experts/config.py)."""
import math
from dataclasses import dataclass
import ttnn


@dataclass
class ExpertConfig:
    """Core expert configuration (HF text_config fields)."""
    num_experts: int = 128
    hidden_size: int = 2304
    intermediate_size: int = 1152          # F; gate_up_proj is [E, 2F, D]
    num_experts_per_tok: int = 8
    gate_softcap: float = 4.0              # Inkling2LoopSoftcappedSwiGLU: softcap4(g)*sigmoid(g)*softcap25(u)
    up_softcap: float = 25.0
    route_scale: float = 8.0
    router_dtype: ttnn.DataType = ttnn.float32   # routing runs in fp32 as in the original


@dataclass
class ProgramConfig:
    """Grid sizes for the sparse matmuls; the MatmulMultiCoreReuseMultiCast1DProgramConfig boilerplate
    is derived from the shapes (single source of truth in _build_matmul_config).
    Decode defaults are measured (trace-timed, P150a): the kernel wants the grid to
    match the N-tile count exactly (N=2304 -> 72 tiles -> 72 cores, per_core_N=1) and a wide K block
    (in0_block_w=6 = 192 K per iteration); the 24-core / 1-tile setup it replaces was latency-bound:
    gate_up 1420 -> 146 us, down 716 -> 82 us per call."""
    decode_gate_up_cores: tuple = (9, 8)
    decode_down_cores: tuple = (9, 8)
    decode_gate_up_in0_block_w: int = 6
    decode_down_in0_block_w: int = 6
    decode_gate_up_subblock_w: int = 1
    decode_down_subblock_w: int = 1

    def _build_matmul_config(self, cores, m, n, in0_block_w=1, out_subblock_w=1, k=None):
        core_x, core_y = cores
        num_cores = core_x * core_y
        Nt = int(math.ceil(n / 32))
        per_core_N = (Nt + num_cores - 1) // num_cores
        if k is not None:
            Kt = int(math.ceil(k / 32))
            if Kt % in0_block_w != 0:
                divisors = [d for d in range(2, in0_block_w + 1) if Kt % d == 0]
                in0_block_w = max(divisors) if divisors else Kt
        out_subblock_w = min(out_subblock_w, 8)
        if per_core_N % out_subblock_w != 0:
            divisors = [d for d in range(1, out_subblock_w) if per_core_N % d == 0]
            out_subblock_w = max(divisors)
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(core_x, core_y),
            in0_block_w=in0_block_w, out_subblock_h=1, out_subblock_w=out_subblock_w,
            out_block_h=1, out_block_w=out_subblock_w,
            per_core_M=max(32, m) // 32, per_core_N=per_core_N,
            fuse_batch=False, fused_activation=None, mcast_in0=True,
        )

    # Prefill (dense over experts): batched [E,rows,K] x [E,K,N]. These kernels loop the expert (batch) dim inside
    # each core and only spread the rows x N of ONE expert over the grid, so the grid is (ceil(N/32/pcN), rows/32)
    # and the 679 MB of gate/up weights stream through <= 11 cores. Measured on P150a:
    # per_core_N=8, in0_block_w=8 -> 3.74 ms (rows=32) / 5.07 ms (rows=128) vs 5.50 / 7.24 with the default config;
    # the DRAM floor for reading them once is ~1.7 ms (390 GB/s copy).
    def get_prefill_gate_up_config(self, m, n, k=None):
        Mt = max(1, m // 32)
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(9, Mt), per_core_M=1, per_core_N=8, in0_block_w=8,
            out_subblock_h=1, out_subblock_w=1, transpose_mcast=False, fuse_batch=False)

    def get_prefill_down_config(self, m, n, k=None):
        Mt = max(1, m // 32)
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(          # K = F = 36 tiles: in0_block_w must divide it
            compute_with_storage_grid_size=ttnn.CoreCoord(9, Mt), per_core_M=1, per_core_N=8, in0_block_w=4,
            out_subblock_h=1, out_subblock_w=1, transpose_mcast=False, fuse_batch=False)

    def get_decode_gate_up_config(self, m, n, k=None):
        return self._build_matmul_config(self.decode_gate_up_cores, m, n, self.decode_gate_up_in0_block_w, self.decode_gate_up_subblock_w, k)

    def get_decode_down_config(self, m, n, k=None):
        return self._build_matmul_config(self.decode_down_cores, m, n, self.decode_down_in0_block_w, self.decode_down_subblock_w, k)
