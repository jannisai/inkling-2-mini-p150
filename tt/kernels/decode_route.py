"""Select and normalize the eight active experts of one decode row."""
import os
from pathlib import Path

import ttnn

from .headrows import NUM_CBS, f32_bits
from .rownorm import _vector_unpack_mode
from .worker_grid import decode_workers


def route_row(logits, bias, scale):
    return route_rows([logits], bias, scale)[0]


def route_rows(rows, bias, scale):
    if not rows or any(row.shape[-1] != 128 or row.shape[-2] != 1 or row.dtype != ttnn.float32 for row in rows):
        raise ValueError("Expected 128 FP32 router logits per decode row")
    return _route(rows, bias, scale, len(rows))


def route_panel(panel, count, bias, scale):
    """Translate the packed gate/up panel order into independent ordered top-eight routes."""
    if not 2 <= count <= 32 or tuple(panel.shape) != (1, 1, 32, 128) or panel.dtype != ttnn.float32:
        raise ValueError("Expected a 32-row FP32 routing panel")
    return _route([panel], bias, scale, count, packed=True)


def _route(rows, bias, scale, count, *, packed=False):
    first = rows[0]
    device = first.device()
    shape = ttnn.Shape((1, 1, 1, 8))
    # Every active gate and down reader needs this 16-byte page. It
    # lives for just one visit. Keep single-row launchers unchanged.
    use_l1 = packed and os.getenv("INKLING_EXPERT_IDS_L1") == "1"
    memory = ttnn.L1_MEMORY_CONFIG if use_l1 else ttnn.DRAM_MEMORY_CONFIG
    outputs = [(ttnn.allocate_tensor_on_device(shape, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, device, memory),
                ttnn.allocate_tensor_on_device(shape, ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG))
               for _ in range(count)]
    grid = device.compute_with_storage_grid_size()
    from .qkv_stage import append_reads
    staged = append_reads("route", count)
    coords, cores = (staged.coords, staged.cores) if staged else decode_workers(grid.x, count)
    directory = Path(__file__).with_suffix("")
    constants = [a for x in (first, bias, *outputs[0]) for a in ttnn.TensorAccessorArgs(x).get_compile_time_args()]
    defines = [("ROUTER_ZERO_DMA", "1")] if os.getenv("INKLING_ROUTER_ZERO_DMA") == "1" else []
    live = [("ROUTER_LIVE", "1")] if os.getenv("INKLING_ROUTE_LIVE") == "1" else []
    # A wider group regressed on card, even though its router alone got faster.
    if packed and count <= 16 and os.getenv("INKLING_ROUTE_RESULT") == "1":
        live.append(("ROUTE_RESULT", "1"))
    defines.extend(live)
    if packed:
        # Each pair i and i+16 occupies adjacent physical rows, interleaved across the faces.
        defines.append(("ROUTER_TILE", "1"))
        addresses = [(c, [t.buffer_address() for t in (first, bias, *out)] +
                      [(i >> 4) * 64 + (i & 8) * 256 + (i & 7) * 128])
                     for i, (c, out) in enumerate(zip(coords, outputs, strict=True))]
    else:
        addresses = [(c, [x.buffer_address() for x in (row, bias, *out)]) for c, row, out in zip(coords, rows, outputs)]
    compute = ttnn.ComputeConfigDescriptor()
    compute.fp32_dest_acc_en = True
    compute.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
    for idx in (0, 1, 4, 5):
        modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)
    kernels = [
        ttnn.KernelDescriptor(kernel_source=str(directory/'select.cpp'), core_ranges=cores,
                              config=ttnn.ReaderConfigDescriptor(), compile_time_args=constants,
                              runtime_args=addresses, defines=defines),
        ttnn.KernelDescriptor(kernel_source=str(directory/'math.cpp'), core_ranges=cores, config=compute,
                              compile_time_args=[f32_bits(scale)], runtime_args=[], defines=live)]
    buffers = []
    for idx in range(8):
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.float32, page_size=4096)
        buffers.append(ttnn.CBDescriptor(total_size=4096, core_ranges=cores, format_descriptors=[fmt]))
    more = []
    if staged:
        more = staged.tensors
        kernels.append(staged.kernel)
    ttnn.generic_op([*rows, bias, *more, *(t for out in outputs for t in out)], ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers))
    return outputs
