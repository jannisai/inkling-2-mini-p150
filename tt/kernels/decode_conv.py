"""Four-tap static convolution of one decode row, updating the canonical FP32 history."""
from pathlib import Path
import os
import struct

import ttnn

from .worker_grid import decode_workers, row_major_workers
from .headrows import NUM_CBS
from .rownorm import _vector_unpack_mode


def convolve(x, history, current_weight, past_weights):
    return _run(x, history, current_weight, past_weights, None)


def span(x, history, current_weight, past_weights, tokens, residual=None):
    if tokens not in (1, 2, 3) or x.shape[-2] < tokens:
        raise ValueError("Expected one to three causal inputs")
    if x.dtype != ttnn.float32:
        x = ttnn.typecast(x, ttnn.float32)
    return _run(x, history, current_weight, past_weights, None, tokens, residual)


def dynamic(x, history, static_taps, per_head_taps, scale):
    """Four per-head corrections and one canonical history update, with 128 features per head."""
    if tuple(per_head_taps.shape) != (1, 1, 1, 32) or x.shape[-1] != 1024:
        raise ValueError("Expected eight heads with four dynamic taps each")
    return _run(x, history, static_taps, per_head_taps, scale)


def request_rows(rows, histories, current_weights, past_weights, residuals=None):
    """Run one independent static four-tap convolution per active physical slot. One row: the one-row program
    (a wave of the rows of one sequence, multi_stream.depth_waves)."""
    slots = len(rows)
    if slots < 1 or any(len(arr) != slots for arr in (histories, current_weights, past_weights)):
        raise ValueError("Expected matching convolution arguments for every slot")
    if residuals is not None and len(residuals) != slots:
        raise ValueError("Each slot needs its own residual")
    width = rows[0].shape[-1]
    if any(tuple(x.shape) != (1, 1, 1, width) for x in rows):
        raise ValueError("Slot convolutions require equal-width single decode rows")
    if any(tuple(h.shape) != (1, 1, 3, width) for h in histories):
        raise ValueError("Slot convolutions require three history rows")
    if len({h.buffer_address() for h in histories}) != slots:
        raise ValueError("Two active slots share a convolution history")
    if residuals is not None and any(tuple(r.shape) != (1, 1, 1, width) or r.dtype != ttnn.float32 for r in residuals):
        raise ValueError("Residuals must be single FP32 rows")
    xs = [x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32) for x in rows]
    groups = list(zip(xs, histories, current_weights, past_weights))
    if residuals is not None:
        groups = [(*group, residual) for group, residual in zip(groups, residuals)]
    # TensorAccessor uses the placement of the first slot for each role. Heterogeneous
    # placements stay on individual descriptors. No history has been written yet.
    def placement(group):
        return [list(ttnn.TensorAccessorArgs(t).get_compile_time_args()) for t in group]
    first = placement(groups[0])
    if slots == 1 or any(placement(group) != first for group in groups[1:]):
        return [_run(*group[:4], None, tokens=int(residuals is not None),
                     residual=group[4] if residuals is not None else None) for group in groups]
    return _run(*groups[0][:4], None, tokens=int(residuals is not None),
                residual=None if residuals is None else residuals[0], requests=groups)


def _run(x, history, current_weight, past_weights, scale, tokens=0, residual=None, requests=None, norm=False, span_length=1):
    width = x.shape[-1]
    device = x.device()
    columns = width // 32
    grid = device.compute_with_storage_grid_size()
    span_limit = 8 if (os.getenv("INKLING_VERIFY_FOUR") == os.getenv("INKLING_VERIFY_EIGHT") == "1") else 4
    if span_length != 1 and (not requests or not 2 <= span_length <= span_limit or len(requests)%span_length
                            or scale is None or tokens or residual is not None or norm):
        raise ValueError(f"A dynamic convolution span needs complete groups of two to {span_limit} inputs")
    slots = len(requests)//span_length if requests else 1
    workers = min(columns, grid.x * grid.y // slots)
    if width % 32 or workers == 0 or tuple(history.shape) != (1, 1, 3, width):
        raise ValueError("Expected a full row of channels and three rows of history")
    outputs = [ttnn.allocate_tensor_on_device(x.shape, ttnn.float32, ttnn.TILE_LAYOUT,
                                              device, ttnn.DRAM_MEMORY_CONFIG) for _ in range(slots*span_length)]
    output = outputs[0]
    shared = requests is not None or os.getenv("INKLING_CONV_DISPATCH") == "shared"
    if shared:
        _, cores = row_major_workers(grid.x, workers * slots, grouped=True)
        jobs = []
    else:
        coords, cores = decode_workers(grid.x, workers)
        jobs = [(c, i * columns // workers, (i + 1) * columns // workers)
                for i, c in enumerate(coords)]
    geometry = [columns, workers, grid.x]
    inputs = [x, history, current_weight, past_weights]
    if residual is not None:
        inputs.append(residual)
    params, addresses = [], []
    for tensor in inputs:
        params.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
        addresses.append(tensor.buffer_address())

    reader_addresses = addresses
    writer_addresses = [output.buffer_address(), tokens or 1]
    if requests:
        # Each role uses its own stride after the common geometry words. One descriptor
        # covers all slots, and every core writes only its request's history and output.
        inputs = [t for group in requests for t in group]
        reader_addresses = [span_length*len(requests[0])] + [t.buffer_address() for t in inputs]
        writer_addresses = ([2] + [word for out in outputs for word in (out.buffer_address(), 1)] if span_length==1 else
                            [span_length] + [out.buffer_address() for out in outputs])

    def kernel(name, config, constants, runtime, addresses):
        return ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix("") / name),
                                     core_ranges=cores, config=config,
                                     compile_time_args=constants, runtime_args=runtime,
                                     common_runtime_args=geometry + addresses if shared else [],
                                     defines=defines)

    defines = [("DYNAMIC_TAPS", "1"), ("DECODE_HEIGHT_SUM", "1")] if scale is not None else []
    if os.getenv("INKLING_VERIFY_FOUR") == "1":
        defines.append(("EXTRA_LAG", "1"))
        if os.getenv("INKLING_VERIFY_EIGHT") == "1":
            defines.append(("ARCHIVE_LAGS", "1"))
    if norm:
        if requests or not shared or tokens!=1 or residual is None or columns!=72 or workers>=grid.x*grid.y:
            raise ValueError("Fused RMS needs a single shared 2304-wide convolution and a spare worker")
        target=device.worker_core_from_logical_core(ttnn.CoreCoord(workers%grid.x,workers//grid.x))
        defines.extend([("CONV_NORM_X",str(target.x)),("CONV_NORM_Y",str(target.y))])
    if span_length > 1:
        defines.append(("INK_VERIFY_SPAN",str(span_length)))
    if requests:
        defines.append(("INK_CONV_REQUESTS", "1"))
    if shared:
        defines.append(("INK_CONV_SHARED", "1"))
    if os.getenv("INKLING_CONV_ZERO_DMA") == "1":
        defines.append(("CONV_ZERO_DMA", "1"))
    if residual is not None:
        defines.append(("ADD_RESIDUAL", "1"))
    config = ttnn.ComputeConfigDescriptor()
    config.fp32_dest_acc_en = True
    config.math_approx_mode = False
    config.math_fidelity = ttnn.MathFidelity.HiFi4
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
    modes[:2] = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 2
    if scale is not None:
        modes[5] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if residual is not None:
        modes[7] = ttnn.UnpackToDestMode.UnpackToDestFp32
    config.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)
    kernels = [
        kernel("time_read.cpp" if span_length>1 else "span_read.cpp" if tokens else "dynamic_read.cpp" if scale is not None else "read.cpp",
               ttnn.ReaderConfigDescriptor(), ([tokens] if tokens else []) + params,
               [(c, addresses + [begin, end]) for c, begin, end in jobs], reader_addresses),
        kernel("../prefill_conv/compute.cpp" if scale is not None else "compute.cpp", config,
               [struct.unpack("<I", struct.pack("<f", scale))[0]] if scale is not None else [], [(c, [end - begin]) for c, begin, end in jobs], []),
        kernel("time_write.cpp" if span_length>1 else "write.cpp", ttnn.WriterConfigDescriptor(),
               list(ttnn.TensorAccessorArgs(output).get_compile_time_args()),
               [(c, [output.buffer_address(), begin, end, tokens or 1]) for c, begin, end in jobs],
               writer_addresses),
    ]
    buffers = []
    for index, tiles in [(0, 4), (1, 4), (2, 1)] + ([(5, 4)] if scale is not None else []) + ([(7, 1)] if residual is not None else []):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=4096)
        buffers.append(ttnn.CBDescriptor(total_size=4096 * tiles, core_ranges=cores,
                                         format_descriptors=[fmt]))
    if span_length>1:
        for i in (6,7):
            fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=4096)
            buffers.append(ttnn.CBDescriptor(total_size=4096, core_ranges=cores, format_descriptors=[fmt]))
    semaphores = []
    if norm:
        from .convolved_norm import extend
        normalized, sem = extend(device, output, kernels, buffers, workers)
        semaphores.append(sem)
        outputs.append(normalized)
    ttnn.generic_op([*inputs, *outputs], ttnn.ProgramDescriptor(kernels=kernels,cbs=buffers,semaphores=semaphores))
    if norm:
        return output, normalized
    return outputs if requests else output
