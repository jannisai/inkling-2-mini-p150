# SPDX-License-Identifier: MIT
"""Inkling-2-Mini MoE experts: 128 routed experts, top-8 sigmoid routing, softcapped SwiGLU.
    output = Experts(mesh_device, config, state_dict, prefix="mlp", weight_dtype=ttnn.bfloat8_b)(hidden_states)
hidden_states: [1,1,S,D] bf16 TILE -> [1,1,S,D] bf16. Auto-dispatches decode (S == 1, fused
ttnn.sparse_matmul) / prefill (S > 1, dense batched matmul)."""
import ttnn
from .config import ExpertConfig, ProgramConfig
from .weights import ExpertWeights
from .decode import decode_forward
from .prefill import prefill_forward


def _matmul_ck(fidelity):
    return ttnn.WormholeComputeKernelConfig(math_fidelity=fidelity, math_approx_mode=False,
                                            fp32_dest_acc_en=True, packer_l1_acc=True)


class Experts:
    def __init__(self, mesh_device, config: ExpertConfig, state_dict, prefix="mlp",
                 weight_dtype=ttnn.bfloat8_b, program_config=None, tensor_cache_path=None):
        self.mesh_device = mesh_device
        self.config = config
        self.program_config = program_config or ProgramConfig()
        self.weights = ExpertWeights(mesh_device, state_dict, prefix, config, weight_dtype, tensor_cache_path)
        # expert matmuls at the bf16 floor (HiFi2); the router logits feed a discrete top-k -> HiFi3 f32 floor
        self.ck_mm = _matmul_ck(ttnn.MathFidelity.HiFi2)
        self.ck_router = _matmul_ck(ttnn.MathFidelity.HiFi3)

    # forward(..., f32_rows=True) may return the decode row as float32 holding the bf16 values (see decode_forward)
    accepts_f32_rows = True

    def forward(self, hidden_states, f32_rows=False):
        """hidden_states: [1,1,S,D] bf16 -> [1,1,S,D] bf16 (float32 rows of bf16 values with f32_rows, decode)."""
        if hidden_states.shape[-2] == 1:
            return decode_forward(hidden_states, self.weights, self.config, self.program_config, self.ck_mm,
                                  self.ck_router, f32_rows=f32_rows)
        return prefill_forward(hidden_states, self.weights, self.config, self.ck_mm, self.ck_router, self.program_config)

    __call__ = forward
