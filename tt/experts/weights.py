# SPDX-License-Identifier: MIT
"""Expert weights for Inkling-2-Mini from an HF-named layer state dict (experts dequantized upstream to bf16):
    mlp.gate.weight [E, D] f32, mlp.gate.e_score_correction_bias [E] f32
    mlp.experts.gate_up_proj [E, 2F, D] bf16,  mlp.experts.down_proj [E, D, F] bf16
Device layout: router weight [1,1,D,E] f32 (x @ W^T); experts stacked for ttnn.sparse_matmul:
    gate_up [1,E,D,2F], down [1,E,F,D] in weight_dtype (bfloat8_b default; bf16 for exactness tests).
The expert stacks are also reshaped to 3-D [E,D,2F]/[E,F,D] views for the dense (bmm) prefill path."""
import copy
import os
import torch
import ttnn
from .. import rowprog


def get_cache_file_name(tensor_cache_path, name):
    if tensor_cache_path is None:
        return None
    os.makedirs(tensor_cache_path, exist_ok=True)
    return os.path.join(tensor_cache_path, name)


class ExpertWeights:
    def __init__(self, mesh_device, state_dict, prefix, config, weight_dtype=ttnn.bfloat8_b,
                 tensor_cache_path=None):
        E, D, F = config.num_experts, config.hidden_size, config.intermediate_size
        sd = lambda name: state_dict[f"{prefix}.{name}" if prefix else name]
        rw = sd("gate.weight").float()                                                   # [E, D]
        rb = sd("gate.e_score_correction_bias").float()                                  # [E]
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.router_weight = ttnn.as_tensor(rw.T.contiguous().reshape(1, 1, D, E), device=mesh_device, dtype=ttnn.float32,
                                            layout=ttnn.TILE_LAYOUT, memory_config=dram,
                                            cache_file_name=get_cache_file_name(tensor_cache_path, f"{prefix}_router_w"))
        self.router_bias = ttnn.as_tensor(rb.reshape(1, 1, 1, E), device=mesh_device, dtype=ttnn.float32,
                                          layout=ttnn.TILE_LAYOUT, memory_config=dram,
                                          cache_file_name=get_cache_file_name(tensor_cache_path, f"{prefix}_router_b"))
        # Use the router weight in BF16 only for a lossless conversion.
        self.router_weight_bf = None
        self.rowproj = None                                       # INKLING_ROWPROJ part ROUTER: K-split projection
        want_bf = rowprog.rowproj("ROUTER")
        if want_bf and (D, E) == (2304, 128) and torch.equal(rw, rw.bfloat16().float()):
            self.router_weight_bf = ttnn.as_tensor(rw.T.contiguous().reshape(1, 1, D, E), device=mesh_device,
                                                   dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram)
        if rowprog.rowproj("ROUTER") and self.router_weight_bf is not None:
            self.rowproj = rowprog.rowproj_get(mesh_device, D, E)
        self.arange = ttnn.as_tensor(torch.arange(E, dtype=torch.float32).reshape(1, 1, 1, 1, E), device=mesh_device,
                                     dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=dram)
        self.burst = False
        self.weight_dtype = weight_dtype
        self.E, self.D, self.F = E, D, F
        packed = state_dict.get(f"{prefix}._bfp4_layer" if prefix else "_bfp4_layer")
        if packed is not None:
            pack, layer = packed
            self.gate_up = pack.expert(layer, "gate_up", (1, E, D, 2 * F), mesh_device, weight_dtype)
            self.down = pack.expert(layer, "down", (1, E, F, D), mesh_device, weight_dtype)
        else:
            gu = sd("experts.gate_up_proj").transpose(1, 2).contiguous()                      # [E, D, 2F]
            dn = sd("experts.down_proj").transpose(1, 2).contiguous()                         # [E, F, D]
            assert gu.shape == (E, D, 2 * F) and dn.shape == (E, F, D), (gu.shape, dn.shape)
            self.gate_up = ttnn.as_tensor(gu.unsqueeze(0), device=mesh_device, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT,
                                          memory_config=dram, cache_file_name=get_cache_file_name(tensor_cache_path, f"{prefix}_gate_up_{weight_dtype}"))
            self.down = ttnn.as_tensor(dn.unsqueeze(0), device=mesh_device, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT,
                                       memory_config=dram, cache_file_name=get_cache_file_name(tensor_cache_path, f"{prefix}_down_{weight_dtype}"))
        use_burst = weight_dtype == ttnn.bfloat8_b or (
            weight_dtype == ttnn.bfloat4_b and os.getenv("INKLING_COMPACT_EXPERT_BURST") == "1")
        if (os.getenv("INKLING_DECODE_EXPERT_BURST") == "1" and use_burst
                and (E,D,F)==(128,2304,1152) and mesh_device.dram_grid_size().x==8):
            from ..kernels.expert_permute import permute
            self.gate_up=permute(self.gate_up)
            self.down=permute(self.down)
            self.burst=True
        # a zero sparsity tensor: the indexed mode shape-validates it but never reads it
        self.sparsity_dummy = ttnn.as_tensor(torch.zeros(1, 1, 1, E, dtype=torch.bfloat16), device=mesh_device,
                                             dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def canonical(self):
        """Temporary logical order for TTNN operators that require ordinary tiled weights."""
        if not self.burst:
            return self
        from ..kernels.expert_permute import permute
        weights=copy.copy(self)
        weights.gate_up=permute(self.gate_up,inverse=True)
        weights.down=permute(self.down,inverse=True)
        weights.burst=False
        return weights
