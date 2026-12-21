# SPDX-License-Identifier: MIT
"""Normalize the live rows of a DSpark block with the decode RMS kernel."""
from pathlib import Path

import torch
import ttnn

from . import rownorm
from .worker_grid import decode_workers


def pack_gain(host, device, dtype):
    dense = rownorm.dense_weight(host.detach().bfloat16().float().cpu().numpy())
    return ttnn.from_torch(torch.from_numpy(dense), device=device, dtype=dtype, layout=ttnn.TILE_LAYOUT)


def apply(x, packed, eps):
    """The four tap projections round to BF16 immediately after RMS as well."""
    assert x.dtype == packed.dtype and x.dtype in (ttnn.bfloat16, ttnn.float32)
    assert tuple(x.shape)[:2] == (1, 1) and x.shape[-1] == 2304
    assert x.layout == ttnn.TILE_LAYOUT and packed.layout == ttnn.TILE_LAYOUT
    assert tuple(packed.shape) == (1, 1, 32, 96)
    device = x.device()
    rows = x.shape[-2]
    grid = device.compute_with_storage_grid_size()
    assert 1 <= rows <= grid.x*grid.y
    coords, cores = decode_workers(grid.x, rows)
    out = ttnn.allocate_tensor_on_device(x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    tensors = [x, packed, out]
    args = [t.buffer_address() for t in tensors]
    rt = [(c, [*args, row]) for row, c in enumerate(coords)]
    access = [a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    path = Path(__file__).with_suffix("")
    piece = 64 if x.dtype == ttnn.float32 else 32
    kernels = [
        ttnn.KernelDescriptor(kernel_source=str(path / "io.cpp"), core_ranges=cores, config=cfg,
                              compile_time_args=[index, piece, *access], runtime_args=rt)
        for index, cfg in enumerate((ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()))
    ]
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.math_approx_mode = False
    cfg.fp32_dest_acc_en = True
    modes = [ttnn.UnpackToDestMode.Default] * rownorm.NUM_CBS
    modes[0] = modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = rownorm._vector_unpack_mode(ttnn)(modes)
    kernels.append(ttnn.KernelDescriptor(
        kernel_source=str(path.parent / "rownorm" / "compute.cpp"), core_ranges=cores, config=cfg,
        compile_time_args=[0, 1, 2, 3, 3, rownorm.f32_bits(1/2304), rownorm.f32_bits(eps)],
        defines=[("ROWNORM_KEEP_DEST", "1"), ("ROWNORM_BF16", "1"), ("ROWNORM_WEIGHTED", "1")],
        runtime_args=[]))
    buffers = []
    for i, dtype in enumerate((x.dtype, x.dtype, ttnn.float32, ttnn.bfloat16, ttnn.bfloat16)):
        size = 2048 if dtype == ttnn.bfloat16 else 4096
        fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=size)
        buffers.append(ttnn.CBDescriptor(total_size=size*(1 if i == 2 else 3), core_ranges=cores,
                                         format_descriptors=[fmt]))
    program = ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers, semaphores=[
        ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, cores, 0)])
    ttnn.generic_op(tensors, program)
    return out
