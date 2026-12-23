"""Exact-order decode softcap using the live BF16 vocabulary rows of the LM-head output; in its greedy form also the
argmax of the softcapped row and the next decode step's inputs (greedy_step)."""
import math
import os
from pathlib import Path

import ttnn

from .headrows import f32_bits
from .worker_grid import row_major_workers

ROOT = Path(__file__).with_suffix("")


def _plan(logits, cap):
    m, width = tuple(logits.shape)[-2:]
    # One logical row per vocabulary row, including faces 2 and 3 of each tile.
    if (tuple(logits.shape)[:-2] != (1, 1) or not 1 <= m <= 32 or logits.dtype != ttnn.bfloat16
            or logits.layout != ttnn.TILE_LAYOUT or cap <= 0):
        raise ValueError("Expected up to thirty-two BF16 tiled vocabulary rows and a positive cap")
    nt = (width + 31) // 32
    blocks = (nt + 15) // 16
    jobs = blocks * m
    grid = logits.device().compute_with_storage_grid_size()
    count = min(grid.x * grid.y, jobs)
    coords, cores = row_major_workers(grid.x, count, grouped=True)
    ranges = [(c, i*jobs//count, (i+1)*jobs//count) for i,c in enumerate(coords)]
    return m, width, nt, blocks, coords, cores, ranges


def _args(v):
    return list(ttnn.TensorAccessorArgs(v).get_compile_time_args())


def _kernel(cores, name, config, constants, runtime, defines=()):
    return ttnn.KernelDescriptor(kernel_source=str(ROOT/name), core_ranges=cores, config=config,
                                 compile_time_args=constants, runtime_args=runtime, defines=list(defines))


def _softcap_kernels(logits, cap, nt, blocks, cores, ranges, correction=None):
    """The reader and the compute kernel, the same in both forms."""
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.math_approx_mode = False
    cfg.fp32_dest_acc_en = True
    constants = [nt, blocks, *_args(logits)]
    extra, defines = [], []
    if correction is not None:
        from .rownorm import _vector_unpack_mode
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[5:7] = [ttnn.UnpackToDestMode.UnpackToDestFp32]*2
        cfg.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)
        projected, bias, first = correction
        constants.extend([*_args(projected), *_args(bias)])
        extra = [projected.buffer_address(), bias.buffer_address(), first]
        defines = [("DRAFT_CORRECTION", "1")]
    return [_kernel(cores, "read.cpp", ttnn.ReaderConfigDescriptor(), constants,
                    [(c,[logits.buffer_address(),lo,hi,*extra]) for c,lo,hi in ranges], defines),
            _kernel(cores, "math.cpp", cfg, [f32_bits(float(cap))], [(c,[hi-lo]) for c,lo,hi in ranges], defines)]


def _corrected(logits, cap, correction):
    """Read a window of draft logits and add the rounded Markov correction before softcap."""
    m, width, nt, blocks, _, _, _ = _plan(logits, cap)
    projected, bias, first = correction
    count = tuple(projected.shape)[-2]
    if (not isinstance(first, int) or first < 0 or count < 1 or first + count > m or
            any(tuple(t.shape) != (1,1,n,width) or t.dtype != ttnn.float32 or
                t.layout != ttnn.TILE_LAYOUT or t.device() != logits.device()
                for t,n in ((projected,count),(bias,1)))):
        raise ValueError("Expected FP32 correction rows and one FP32 bias for a window of the logits")
    grid = logits.device().compute_with_storage_grid_size()
    workers = min(grid.x * grid.y, count*blocks)
    coords, cores = row_major_workers(grid.x, workers, grouped=True)
    ranges = [(c,i*count*blocks//workers,(i+1)*count*blocks//workers) for i,c in enumerate(coords)]
    return count, width, nt, blocks, coords, cores, ranges


def _correction_buffers(correction):
    return [(i,ttnn.float32,4096,2) for i in (5,6)] if correction is not None else []


def _correction_parity(correction):
    return [("DRAFT_ODD", "1")] if correction is not None and correction[2] % 2 else []


def _buffers(cores, extra=()):
    buffers = []
    for index, dtype, size, pages in ((0,ttnn.bfloat16,2048,2), (2,ttnn.float32,4096,2), *extra):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index,data_format=dtype,page_size=size)
        buffers.append(ttnn.CBDescriptor(core_ranges=cores,total_size=pages*size,format_descriptors=[fmt]))
    return buffers


def apply(logits, cap, row_major=False, *, correction=None):
    """row_major (INKLING_ROW_LOGITS): the result as the row-major float32 tensor the host reads, written by this
    program in place of a tiled result and an untilize program behind it."""
    m, width, nt, blocks, coords, cores, ranges = (
        _plan(logits, cap) if correction is None else _corrected(logits, cap, correction))
    out = ttnn.allocate_tensor_on_device(ttnn.Shape((1,1,m,width)), ttnn.float32,
                                         ttnn.ROW_MAJOR_LAYOUT if row_major else ttnn.TILE_LAYOUT, logits.device(),
                                         ttnn.DRAM_MEMORY_CONFIG)
    ks = [*_softcap_kernels(logits, cap, nt, blocks, cores, ranges, correction),
          _kernel(cores, "write.cpp", ttnn.WriterConfigDescriptor(),
                  [nt,blocks,*([width*4] if row_major else []),*_args(out)],
                  [(c,[out.buffer_address(),lo,hi]) for c,lo,hi in ranges],
                  ([("ROW_MAJOR_OUT","1")] if row_major else []) + _correction_parity(correction))]
    extra = list(correction[:2]) if correction is not None else []
    ttnn.generic_op([logits,out,*extra],ttnn.ProgramDescriptor(
        kernels=ks,cbs=_buffers(cores,_correction_buffers(correction))))
    return out


def _single_value(tensor, dtype, what):
    if (tensor.dtype != dtype or tensor.layout != ttnn.ROW_MAJOR_LAYOUT or tensor.is_sharded()
            or tensor.memory_config().buffer_type != ttnn.BufferType.DRAM):
        raise ValueError(f"Expected {what} as a row-major {dtype} DRAM tensor")


def greedy_step(logits, cap, token, position, ring=None):
    """The greedy form (INKLING_DEVICE_GREEDY): the softcap of the one decoded row as in `apply`, and of it only the
    argmax (the first index of the largest value, as torch.argmax gives it for the row-major float32 logits that
    `apply(row_major=True)` writes). Instead of the logits the program writes the next decode step's inputs in place:
    the token into `token` (uint32, one value), `position` (int32, one value) plus one, and with `ring` = (metadata,
    ring pages R, block size B) the sliding ring's int32 metadata row (pages at 0..R-1, the position within them last)
    as tt/long_context.py decode_pages gives it for the next position. Returns the token as the first value of a
    row-major uint32 [1, 1, 1, 16] tensor (what the host reads)."""
    m, width, nt, blocks, coords, cores, ranges = _plan(logits, cap)
    if m != 1:
        raise ValueError("The greedy form decodes one row")
    _single_value(token, ttnn.uint32, "the token input")
    _single_value(position, ttnn.int32, "the position")
    device = logits.device()
    tensors = [logits, token, position]
    pages = block = length = 0
    if ring is not None:
        metadata, pages, block = ring
        _single_value(metadata, ttnn.int32, "the ring metadata")
        length = int(tuple(metadata.shape)[-1])
        if pages < 1 or block < 1 or length < pages + 1 or math.prod(tuple(metadata.shape)) != length:
            raise ValueError(f"Expected one ring metadata row of at least {pages} pages and the position")
        tensors.append(metadata)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device,
                                         ttnn.DRAM_MEMORY_CONFIG)
    tensors.append(out)
    count = len(coords)
    leader = device.worker_core_from_logical_core(coords[0])
    addresses = [token.buffer_address(), position.buffer_address(),
                 metadata.buffer_address() if ring is not None else 0, out.buffer_address()]
    constants = [nt, blocks, width, count, pages, block, length, *_args(token), *_args(position),
                 *(_args(metadata) if ring is not None else []), *_args(out)]
    ks = [*_softcap_kernels(logits, cap, nt, blocks, cores, ranges),
          _kernel(cores, "greedy.cpp", ttnn.WriterConfigDescriptor(), constants,
                  [(c,[lo,hi,i,leader.x,leader.y,*addresses]) for i,(c,lo,hi) in enumerate(ranges)],
                  [("RING","1")] if ring is not None else [])]
    slots = (16 * count + 63) // 64 * 64
    io = 128 + (4 * length + 63) // 64 * 64
    buffers = _buffers(cores, ((3, ttnn.uint32, slots, 1), (4, ttnn.uint32, io, 1)))
    semaphores = [ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, cores, 0)]
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=ks, cbs=buffers, semaphores=semaphores))
    return out


def greedy_rows(logits, cap, *, token_map=None, margin=False, correction=None, offer=None):
    """Argmax per softcapped row. No decode input is modified until the caller accepts a prefix."""
    m, width, nt, blocks, available, _, _ = (
        _plan(logits, cap) if correction is None else _corrected(logits, cap, correction))
    device = logits.device()
    per_row = len(available) // m
    if not per_row:
        raise ValueError("Need at least one softcap worker per row")
    coords, cores = row_major_workers(device.compute_with_storage_grid_size().x, per_row * m, grouped=True)
    first = 0
    if offer is not None:
        out, first = offer
        if (m!=1 or not margin or len(out.shape)!=2 or out.shape[1]!=16 or not 0<=first<out.shape[0]
                or out.dtype!=ttnn.uint32 or out.layout!=ttnn.ROW_MAJOR_LAYOUT or out.device()!=device
                or out.memory_config()!=ttnn.DRAM_MEMORY_CONFIG):
            raise ValueError("Expected a single-slot margin in the proposal table")
    else:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([m, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device,
                                             ttnn.DRAM_MEMORY_CONFIG)
    stripes = os.getenv("INKLING_GREEDY_STRIPES", "0")
    if ((stripes == "1" or (stripes == "auto" and m >= 4 and width >= 65536))
            and correction is None and not margin and token_map is None and m >= 2 and width >= 64 and len(available) >= 2):
        return _stripe_winners(logits, cap, out, m, width, available)
    ranges, runtime = [], []
    for row in range(m):
        leader = device.worker_core_from_logical_core(coords[row * per_row])
        for worker in range(per_row):
            c = coords[row * per_row + worker]
            lo = row * blocks + worker * blocks // per_row
            hi = row * blocks + (worker + 1) * blocks // per_row
            ranges.append((c, lo, hi))
            runtime.append((c, [lo, hi, worker, leader.x, leader.y, out.buffer_address(), first+row]))
    defines, extra, tensors = [("ROW_IDS", "1")], [], [logits, out]
    if margin:
        defines.append(("DRAFT_MARGIN", "1"))
        if os.getenv("INKLING_SAMPLE_PAIR"):
            defines.append(("DRAFT_PAIR", "1"))
    if token_map is not None:
        if (width % 16 or tuple(token_map.shape) != (width//16, 16)
                or token_map.dtype != ttnn.uint32 or token_map.layout != ttnn.ROW_MAJOR_LAYOUT
                or token_map.device() != device):
            raise ValueError("Expected one on-device uint32 vocabulary ID per draft column")
        defines.append(("TOKEN_MAP", "1"))
        extra = _args(token_map)
        tensors.append(token_map)
        for _, args in runtime:
            args.append(token_map.buffer_address())
    if correction is not None:
        tensors.extend(correction[:2])
        defines.extend(_correction_parity(correction))
    ks = [*_softcap_kernels(logits, cap, nt, blocks, cores, ranges, correction),
          _kernel(cores, "greedy.cpp", ttnn.WriterConfigDescriptor(),
                  [nt, blocks, width, per_row, *_args(out), *extra], runtime, defines)]
    slots = (16 * per_row + 63) // 64 * 64
    buffers = _buffers(cores, ((3, ttnn.uint32, slots, 1), (4, ttnn.uint32, 64, 1), *_correction_buffers(correction)))
    semaphores = [ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, cores, 0)]
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=ks, cbs=buffers, semaphores=semaphores))
    return out


def _stripe_winners(logits, cap, out, rows, width, coords):
    """Scan every full tile once across all rows with a separate short tail."""
    tiles, tail = divmod(width, 32)
    stripes = min(tiles, len(coords) - int(bool(tail)))
    count = stripes + int(bool(tail))
    device = logits.device()
    coords, cores = row_major_workers(device.compute_with_storage_grid_size().x, count, grouped=True)
    root = device.worker_core_from_logical_core(coords[0])
    inputs, reductions, outputs = [], [], []
    for i, c in enumerate(coords):
        if i < stripes:
            begin, end, cols = i * tiles // stripes, (i+1) * tiles // stripes, 32
        else:
            begin, end, cols = tiles, tiles+1, tail
        inputs.append((c, [logits.buffer_address(), begin, end]))
        reductions.append((c, [end - begin]))
        outputs.append((c, [i, begin, cols, root.x, root.y, out.buffer_address()]))
    math_cfg = ttnn.ComputeConfigDescriptor()
    math_cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    math_cfg.math_approx_mode = False
    math_cfg.fp32_dest_acc_en = True
    kernels = [
        _kernel(cores, "stripe_read.cpp", ttnn.ReaderConfigDescriptor(), _args(logits), inputs),
        _kernel(cores, "stripe_math.cpp", math_cfg, [f32_bits(float(cap))], reductions),
        _kernel(cores, "stripe_write.cpp", ttnn.WriterConfigDescriptor(), [rows, count, *_args(out)], outputs)]
    stride = (rows*8 + 63)//64 * 64
    buffers = []
    for index, fmt, size, pages in ((0, ttnn.bfloat16, 2048, 8), (2, ttnn.float32, 4096, 2),
                                     (3, ttnn.uint32, stride, count), (4, ttnn.uint32, 64, rows)):
        page = ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=size)
        buffers.append(ttnn.CBDescriptor(core_ranges=cores, total_size=pages*size, format_descriptors=[page]))
    ready = ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, cores, 0)
    ttnn.generic_op([logits, out], ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers, semaphores=[ready]))
    return out
