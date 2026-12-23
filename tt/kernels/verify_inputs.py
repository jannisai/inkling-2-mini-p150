# SPDX-License-Identifier: MIT
"""One host upload per packed target block, with in-place per-slot routing metadata."""
from pathlib import Path
import os

import torch
import ttnn

from .worker_grid import row_major_workers


class PackedVerifierInputs:
    @classmethod
    def for_model(cls, model, inputs):
        if os.getenv("INKLING_MTP_INPUT_ROWS") != "1" or not model.long_context:
            return None
        sliding = next(layer.attn for layer in model.layers if layer.is_sliding)
        return cls(model.mesh_device, model.block_size, sliding.max_num_blocks, inputs)

    def __init__(self, device, block, pages, inputs):
        n = len(inputs)
        if not 1 <= pages <= 17 or block != 64 or not 2 <= n <= 48:
            raise ValueError("Invalid packed verification layout")
        self.n = n
        self.inputs = inputs
        pad = (pages+7)//8*8
        grid = device.compute_with_storage_grid_size()
        if grid.x * grid.y < n:
            raise ValueError("Need one worker per target row")
        control = self.control = ttnn.zeros((n,16), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        coords, cores = row_major_workers(grid.x, n, grouped=True)
        self.tensors = [control]
        args = []
        for i, (tok, pos, local, _) in enumerate(inputs):
            for t, width, dtype in ((tok,1,ttnn.uint32), (pos,1,ttnn.int32), (local,pad+1,ttnn.int32)):
                if (t is None or tuple(t.shape) != (1,width) or t.layout != ttnn.ROW_MAJOR_LAYOUT
                        or t.dtype != dtype or t.device() != device or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
                    raise ValueError("Unexpected verification buffer")
            self.tensors.extend((tok,pos,local))
            args.append((coords[i], [control.buffer_address(), tok.buffer_address(), pos.buffer_address(),
                                     local.buffer_address(), i]))
        ct = [block, pages]
        for t in self.tensors[:4]:
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        kernel = ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix(".cpp")), core_ranges=cores,
                                       config=ttnn.ReaderConfigDescriptor(), compile_time_args=ct, runtime_args=args)
        fmt = ttnn.CBFormatDescriptor(buffer_index=0,data_format=ttnn.uint32,page_size=256)
        cb = ttnn.CBDescriptor(total_size=256,core_ranges=cores,format_descriptors=[fmt])
        self.program = ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb])

    def submit(self, values, forbidden=None):
        if len(values) != self.n:
            raise ValueError("One token and position required per target row")
        # On paused rows the sliding window advances into its free space,
        # while full attention uses a short throwaway page. Real rows use
        # the same absolute position for both.
        source = torch.tensor([[int(v[0]), int(v[1]), int(v[2] if len(v) == 3 else v[1])] + [0]*13
                               for v in values], dtype=torch.int32)
        # The first three control words describe the original target row.
        # The remaining 13 words hold a count and up to 12 masked token IDs.
        if forbidden is not None:
            if len(forbidden) != self.n:
                raise ValueError("Missing mask rows")
            for i, ids in enumerate(forbidden):
                if not ids:
                    continue
                if len(ids) > 12 or min(ids) < 0 or max(ids) >= 199998:
                    raise ValueError("Invalid generated-token mask")
                source[i, 3:4+len(ids)] = torch.tensor([len(ids), *ids], dtype=torch.int32)
        host = ttnn.from_torch(source, dtype=ttnn.int32,layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(host, self.control)

    def expand(self):
        ttnn.generic_op(self.tensors, self.program)
