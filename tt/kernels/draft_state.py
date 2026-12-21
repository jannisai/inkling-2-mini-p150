# SPDX-License-Identifier: MIT
"""One token's 256-channel DSpark correction state, using eight workers.

A single slot is one logical row. A worker reads only the live row of
the context, recurrent projection and previous state. The final proposal
needs its correction but no subsequent recurrent state.
"""
from pathlib import Path
import ttnn
from .worker_grid import row_major_workers
from .rownorm import _vector_unpack_mode


def step(recurrent, context, state, index, *, terminal=False):
    for t, cols, fmt in ((recurrent, 768, ttnn.float32), (context, 768, ttnn.float32), (state, 256, ttnn.bfloat16)):
        if (tuple(t.shape)[:2] != (1, 1) or t.shape[-1] != cols or not 1 <= t.shape[-2] <= 32
                or t.dtype != fmt or t.layout != ttnn.TILE_LAYOUT or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
            raise ValueError("Expected DSpark projections and state in interleaved DRAM tiles")
    if state.shape[-2] != 1 or recurrent.shape[-2] != 1 or not 0 <= index < context.shape[-2]:
        raise ValueError("Expected one slot and a valid DSpark proposal index")
    device = state.device()
    latent = ttnn.allocate_tensor_on_device(state.spec, device)
    carry = None if terminal else ttnn.allocate_tensor_on_device(state.spec, device)
    live = [recurrent, context, state, latent] + ([] if terminal else [carry])
    coords, cores = row_major_workers(device.compute_with_storage_grid_size().x, 8, grouped=True)
    flags = [("LAST_OFFER", "1")] if terminal else []
    addrs = [t.buffer_address() for t in live]
    args = [(core, [i, index, *addrs]) for i, core in enumerate(coords)]
    layout = [n for t in (recurrent, state) for n in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    root = Path(__file__).with_suffix("")
    def kernel(name, config):
        return ttnn.KernelDescriptor(kernel_source=str(root/name), core_ranges=cores, config=config,
                                     compile_time_args=layout, runtime_args=args, defines=flags)
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en = True
    cfg.dst_full_sync_en = True
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)
    kernels = [kernel("read.cpp",ttnn.ReaderConfigDescriptor()), kernel("math.cpp",cfg),
               kernel("write.cpp",ttnn.WriterConfigDescriptor())]
    cbs = []
    for i, fmt, size, count in [(0,ttnn.float32,4096,2 if terminal else 6),
                                 (1,ttnn.bfloat16,2048,1),(2,ttnn.bfloat16,2048,1 if terminal else 2)]:
        desc = ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=size)
        cbs.append(ttnn.CBDescriptor(total_size=count*size, core_ranges=cores, format_descriptors=[desc]))
    ttnn.generic_op(live, ttnn.ProgramDescriptor(kernels=kernels,cbs=cbs))
    return latent, carry
