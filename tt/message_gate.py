# SPDX-License-Identifier: MIT
"""MessageGate (loop layers, passes 2..3): out = (1 - tanh(Wf g)) * h + tanh(Wm g) * m with
g = Linear_rank64(cat[rmsnorm(h), rmsnorm(m)]). Inputs [1,1,S,D] f32 -> [1,1,S,D] f32."""
import os

import torch
import ttnn
from .attention.operations import rms_norm_fused, matmul_ck


class MessageGate:
    def __init__(self, mesh_device, state_dict, prefix, eps=1e-6):
        p = f"{prefix}." if prefix else ""
        self.mesh_device = mesh_device
        self.eps = eps
        self.ck = matmul_ck()
        dram = ttnn.DRAM_MEMORY_CONFIG
        def dev_w(name):
            w = state_dict[p + name].float()
            return ttnn.as_tensor(w.T.contiguous().reshape(1, 1, w.shape[1], w.shape[0]), device=mesh_device, dtype=ttnn.float32,
                                  layout=ttnn.TILE_LAYOUT, memory_config=dram)
        self.w_down = dev_w("down_proj.weight")            # [1,1,2D,r]
        # The resident controller accepts a BF16 copy when the cast is exact.
        self.w_down_bf = None
        wd = state_dict[p + "down_proj.weight"].float().T.contiguous()
        if os.getenv("INKLING_RESIDENT_CONTROLLER") == "1" and tuple(wd.shape) == (4608, 64) and torch.equal(wd, wd.bfloat16().float()):
            self.w_down_bf = ttnn.as_tensor(wd.reshape(1, 1, 4608, 64), device=mesh_device, dtype=ttnn.bfloat16,
                                            layout=ttnn.TILE_LAYOUT, memory_config=dram)
        self.w_forget = dev_w("forget_gate_proj.weight")   # [1,1,r,D]
        self.w_msg = dev_w("message_gate_proj.weight")     # [1,1,r,D]
        # The fused gate program (kernels/gate_group.py, INKLING_GATE_GROUP): bfloat16 copies of the three matrices
        # where they hold the same numbers (the checkpoint's format), which halves what the program reads; else the
        # float32 tensors. Built with the long-context decode profiles (their gates use the decode controller), so
        # that the switch can be read per call; about 1.2 MB per gate.
        self.group = None
        if ((os.getenv("INKLING_LONG_CONTEXT") == "1" and os.getenv("INKLING_DECODE_CONTROLLER") == "1")
                or os.getenv("INKLING_GATE_GROUP") == "1"):
            mats = [state_dict[p + name].float().T.contiguous() for name in
                    ("down_proj.weight", "forget_gate_proj.weight", "message_gate_proj.weight")]
            if all(torch.equal(w, w.bfloat16().float()) for w in mats):
                self.group = tuple(self.w_down_bf if i == 0 and self.w_down_bf is not None else
                                   ttnn.as_tensor(w.reshape(1, 1, *w.shape), device=mesh_device, dtype=ttnn.bfloat16,
                                                  layout=ttnn.TILE_LAYOUT, memory_config=dram)
                                   for i, w in enumerate(mats))
            else:
                self.group = (self.w_down, self.w_forget, self.w_msg)

    def prompt_norm(self, h, m, norm):
        """Compute the two rank-64 projections and the next weighted norm in a worker."""
        mode = os.getenv("INKLING_FUSED_MESSAGE_ROW", "0")
        if mode == "0" or h.shape[-2] not in (4096, 4224, 8192):
            return None
        if mode not in ("l1", "dram", "share", "pair"):
            raise ValueError("Expected INKLING_FUSED_MESSAGE_ROW=0, l1, dram, share or pair")
        # Peer staging only amortizes at 256 rows of tiles. For 4K and
        # smaller, use the separate controller, expansion and norm.
        if mode in ("share", "pair") and h.shape[-2] != 8192:
            return None
        if (not self.group or self.group[0].dtype != ttnn.bfloat16 or self.w_down_bf is None
                or norm.scale_panel is None or norm.eps != 1e-6 or self.eps != 1e-6
                or not self.local_norm(h) or h.dtype != ttnn.float32 or m.dtype not in (ttnn.float32, ttnn.bfloat16)
                or any(x.memory_config() != ttnn.DRAM_MEMORY_CONFIG for x in (h, m))):
            return None
        from .kernels.fused_message import project
        return project(h, m, *self.group, norm.scale_panel, self.ck, in_l1=mode == "l1",
                       share=int(mode in ("share", "pair")), pair=mode == "pair")

    @staticmethod
    def local_norm(h):
        # Keep only the temporary, until the weighted norm. The longest
        # case needs 688 KiB per core and the single-buffer input reader.
        rows = h.shape[-2]
        wide = (os.getenv("INKLING_BLEND_SWEEP") in ("place", "tile", "1")
                and (rows in (1536, 3072) or (rows == 8192 and os.getenv("INKLING_RMS_IO") == "read")))
        if (os.getenv("INKLING_GATE_NORM_L1") != "1" or os.getenv("INKLING_WEIGHTED_PREFILL_NORM") != "1"
                or (not wide and rows not in (512,1024,2048,4096,4224)) or tuple(h.shape) != (1, 1, rows, 2304)):
            return False
        grid = h.device().compute_with_storage_grid_size()
        return (grid.x, grid.y) == (11, 10)

    def __call__(self, h, m, normalized=None, *, local=False):
        if m.dtype == ttnn.bfloat16 and m.shape[-2] == 8192 and os.getenv("INKLING_PROMPT_MESSAGE_STORE") == "bf16":
            m = ttnn.typecast(m, ttnn.float32)
        if (os.getenv("INKLING_DECODE_CONTROLLER") == "1" and tuple(h.shape) == (1,1,1,2304)
                and self.w_down.shape[-1] == 64 and h.dtype == m.dtype == ttnn.float32):
            from .kernels.rowproj import RowProj
            if not hasattr(self,"decode_controller"):
                self.decode_controller = RowProj(h.device(),4608,64,fp32_inputs=True)
            unit_h, unit_m = normalized if normalized is not None else (None, None)   # either may be known already
            if unit_h is None:
                unit_h = rms_norm_fused(h, self.eps)
            if unit_m is None:
                unit_m = rms_norm_fused(m, self.eps)
            g = self.decode_controller.two_rows(unit_h, unit_m, self.w_down)
        elif (os.getenv("INKLING_MESSAGE_CONTROLLER")=="1" and h.shape[-2]>=128 and h.shape[-2]%32==0
                and h.shape[-1]==2304 and self.w_down.shape[-1]==64 and h.dtype==m.dtype==ttnn.float32):
            if os.getenv("INKLING_PROJECTED_RMS") == "1":
                from .kernels.projected_rms import controller
            else:
                from .kernels.message_controller import controller
            use_bf = (os.getenv("INKLING_RESIDENT_CONTROLLER") == "1" and self.w_down_bf is not None
                      and os.getenv("INKLING_PROJECTED_RMS") == "1" and h.shape[-2] >= 512)
            g=controller(h,m,self.w_down_bf if use_bf else self.w_down,self.eps,self.ck)
        else:
            g = ttnn.concat([rms_norm_fused(h, self.eps), rms_norm_fused(m, self.eps)], dim=-1)
            g = ttnn.matmul(g, self.w_down, compute_kernel_config=self.ck)
        rows = h.shape[-2]
        project_chunk = os.getenv("INKLING_PROJECT_MESSAGES") == "1" and rows >= 128 and rows % 32 == 0
        project_row = os.getenv("INKLING_DECODE_MESSAGE_PROJECTION") == "1" and rows == 1
        if ((project_chunk or project_row) and h.shape[-1] % 32 == 0 and self.w_down.shape[-1] == 64
                and h.dtype == m.dtype == ttnn.float32):
            if (project_chunk and self.group is not None and self.group[1].dtype == ttnn.bfloat16
                    and h.shape[-1] == 2304):
                # The group holds BF16 weights only when the checkpoint
                # round-trips to that type with no lost bits.
                mode = os.getenv("INKLING_MESSAGE_TILES", "0")
                if mode != "0":
                    from .kernels.message_tile import project
                    return project(g, self.group[1], self.group[2], h, m, self.ck, int(mode), local=local)
            from .kernels.message_project import apply
            return apply(g,self.w_forget,self.w_msg,h,m,self.ck)
        if os.getenv("INKLING_MESSAGE_BLEND") == "1" and h.shape[-2] >= 128 and h.shape[-2] % 32 == 0:
            from .kernels.prefill_gate import message
            forget = ttnn.matmul(g, self.w_forget, compute_kernel_config=self.ck)
            gate = ttnn.matmul(g, self.w_msg, compute_kernel_config=self.ck)
            return message(forget, gate, h, m)
        forget = ttnn.tanh(ttnn.matmul(g, self.w_forget, compute_kernel_config=self.ck))
        gate = ttnn.tanh(ttnn.matmul(g, self.w_msg, compute_kernel_config=self.ck))
        return ttnn.add(ttnn.sub(h, ttnn.mul(forget, h)), ttnn.mul(gate, m))
