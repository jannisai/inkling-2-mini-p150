# SPDX-License-Identifier: MIT
"""Stream a BFP8 or mixed BFP8/BFP4 LM head from eight banks. Original P150a implementation.

Each bank has eleven readers. A reader walks complete consecutive strips
of two vocabulary tiles. The opposite data mover reads the hidden tile
once and writes the BF16 scores directly in ordinary vocabulary order.
"""
import json
import os
from pathlib import Path

from . import dense_stream
from .worker_grid import routed_worker_ranges

from .vocab_layout import BANKS as _BANKS, LANES as _LANES, STRIP as _STRIP
from .vocab_layout import MixedHead, choose, map_size, destinations

_STEP = 3
_ROOT = Path(__file__).parent


def jobs(width):
    """Yield (bank, first group, groups) in physical worker order."""
    groups = (width + 32 * _BANKS * _STRIP - 1) // (32 * _BANKS * _STRIP)
    if groups < _LANES:
        raise ValueError("The vocabulary is too small for 11 lanes per bank")
    for lane in range(_LANES):
        lo, hi = groups * lane // _LANES, groups * (lane + 1) // _LANES
        for bank in range(_BANKS):
            yield bank, lo, hi - lo


def pack(device, table):
    import torch

    grid = device.compute_with_storage_grid_size()
    if (grid.x, grid.y, device.dram_grid_size().x) != (11, 10, _BANKS):
        raise ValueError("The vocabulary stream needs an 11 by 10 grid with eight DRAM banks")
    width, hidden = table.shape
    if hidden != 2304:
        raise ValueError("The vocabulary stream expects a 2304-column embedding")
    data = torch.nn.functional.pad(table.float().T.contiguous(), (0, (-width) % 32))
    hot = int(os.getenv("INKLING_VOCAB_HOT") or "0")
    if not hot:
        return dense_stream.weight_tensor(device, data, _STRIP, fmt="bfp8")
    ranks = os.getenv("INKLING_DRAFT_RANKING")
    if not ranks:
        raise ValueError("INKLING_VOCAB_HOT needs the frozen INKLING_DRAFT_RANKING file")
    primary, rest = choose(width, hot, json.loads(Path(ranks).read_text()))
    blocks = data.reshape(hidden, -1, 32)

    def partition(indices, fmt):
        part = blocks.index_select(1, torch.tensor(indices, dtype=torch.int64)).flatten(1).contiguous()
        return dense_stream.weight_tensor(device, part, _STRIP, fmt=fmt), indices

    cold = "bfp8" if os.getenv("INKLING_VOCAB_CHECK") == "1" else "bfp4"
    return MixedHead(width, (partition(primary, "bfp8"), partition(rest, cold)))


def project(x, weight, width, config, *, select=None, exclude=None):
    import ttnn

    if (len(x.shape) != 4 or tuple(x.shape)[:2] != (1, 1) or x.shape[-1] != 2304 or
            x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT or
            x.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
        raise ValueError("Incompatible LM head input")
    if isinstance(weight, MixedHead):
        if width != weight.width:
            raise ValueError("LM head width does not match the output mapping")
        parts = weight.parts
    else:
        if weight.width != (width + 31) // 32 * 32:
            raise ValueError("Incompatible LM head width")
        parts = ((weight, None),)
    for w, _ in parts:
        if (w.k != 2304 or w.strip != _STRIP or w.banks != _BANKS or
                w.tensor.dtype not in (ttnn.bfloat8_b, ttnn.bfloat4_b)):
            raise ValueError("Incompatible LM head weight layout")

    if select is not None:
        if isinstance(weight, MixedHead):
            raise ValueError("A mixed head needs a full row reduction")
        return _best_id(x, weight, width, config, select, exclude)

    def tile(a):
        result = None
        for w, dest in parts:
            result = _tile(a, w, width, config, out=result, dest=dest)
        return result

    # Final-token inference normally takes one tile. For all prompt
    # logits, write both partitions before concatenating row blocks.
    rows = x.shape[2]
    if rows <= 32:
        return tile(x)
    return ttnn.concat([tile(ttnn.slice(x, [0, 0, lo, 0], [1, 1, min(lo + 32, rows), 2304]))
                        for lo in range(0, rows, 32)], dim=2)


def project_words(x, weight, width, config):
    """Emit one 64-byte page per target row and 32-word column group."""
    import ttnn
    rows = x.shape[2]
    nt = (width + 31) // 32
    if not (1 <= rows <= 32 and weight.width == nt * 32 and weight.k == 2304 and
            weight.strip == _STRIP and weight.banks == _BANKS and x.dtype == ttnn.bfloat16
            and x.layout == ttnn.TILE_LAYOUT and x.memory_config() == ttnn.DRAM_MEMORY_CONFIG):
        raise ValueError("Unexpected raw target head")
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([nt * rows, 32]), ttnn.bfloat16,
                                          ttnn.ROW_MAJOR_LAYOUT, x.device(), ttnn.DRAM_MEMORY_CONFIG)
    return _tile(x, weight, width, config, out=out, raw=True)


def _tile(x, weight, width, config, *, out=None, dest=None, order=None, exclude=None, raw=False):
    import ttnn

    device = x.device()
    w = weight.tensor
    kt, nt = weight.k // 32, (width + 31) // 32
    if out is None:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, x.shape[2], width]), ttnn.bfloat16,
                                         ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    streams = ([], [])
    for i, job in enumerate(jobs(weight.width)):
        coord = ttnn.CoreCoord(i % 11, i // 11)
        streams[(i // _BANKS) % 2].append((coord, *job))
    workers = [c for group in streams for c, *_ in group]
    cores = routed_worker_ranges(workers, True)

    def access(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    math = ttnn.ComputeConfigDescriptor()
    math.math_fidelity = config.math_fidelity
    math.math_approx_mode = False
    math.fp32_dest_acc_en = True
    programs = [ttnn.KernelDescriptor(
        kernel_source=str(_ROOT / "selected_mm/math.cpp"), config=math, core_ranges=cores,
        compile_time_args=[kt, _STRIP, _STEP], defines=[("SHARED_INPUT", "1")],
        runtime_args=[(c, [count]) for g in streams for c, _, _, count in g])]
    nocs = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
    slot = 0
    for way, group in enumerate(streams):
        region = routed_worker_ranges([c for c, *_ in group], True)
        reads = [(c, [w.buffer_address(), start * kt * _STRIP * _BANKS + bank, n])
                 for c, bank, start, n in group]
        writes = [(c, [x.buffer_address(), out.buffer_address(), start * _STRIP * _BANKS + bank,
                       n, _STRIP * _BANKS]) for c, bank, start, n in group]
        remap = [("TARGET_ROW_COUNT", str(x.shape[2]))] if raw else []
        params = [kt, _STRIP, nt, *access(x), *access(out)]
        if order is not None:
            params = [kt, _STRIP, width, order.zero_plus, order.zero_minus, order.start,
                      x.shape[2], *access(x), *access(out)]
            for _, args in writes:
                args.extend((slot, *order.words))
                slot += 1
        if exclude is not None:
            masks, offset = exclude
            if (order is None or len(order.words) != 16 or offset < 0
                    or masks.shape[1] != 16 or offset + x.shape[2] > masks.shape[0]):
                raise ValueError("Invalid target mask geometry")
            remap.append(("GENERATED_MASK", "1"))
            params.extend(access(masks))
            for _, args in writes:
                args.extend((masks.buffer_address(), offset))
        if dest is not None:
            remap.append(("SCATTER_VOCAB", str(map_size(width))))
            for _, args in writes:
                args.extend(destinations(width, dest, *args[2:5]))
        programs.append(ttnn.KernelDescriptor(
            kernel_source=str(_ROOT / "vocabulary/read.cpp"), core_ranges=region,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=nocs[way]),
            runtime_args=reads, compile_time_args=[kt, _STRIP, _STEP, weight.tile_bytes, *access(w)]))
        programs.append(ttnn.KernelDescriptor(
            kernel_source=str(_ROOT / ("vocabulary/winner_write.cpp" if order is not None
                                        else "vocabulary/write.cpp")), core_ranges=region,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=nocs[1-way]),
            runtime_args=writes, defines=remap, compile_time_args=params))

    def cb(index, count, size, dtype):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size)
        return ttnn.CBDescriptor(core_ranges=cores, total_size=size * count, format_descriptors=[fmt])

    buffers = [cb(0, kt, 2048, ttnn.bfloat16), cb(1, 2 * kt * _STRIP, weight.tile_bytes, w.dtype),
               cb(2, 3 * _STRIP, 2048, ttnn.bfloat16)]
    if order is not None:
        buffers.append(cb(3, 1, 256, ttnn.uint32))
    inputs = [x, w, out]
    if exclude is not None:
        inputs.append(exclude[0])
        buffers.append(cb(4, 1, 64 * x.shape[2], ttnn.uint32))
    ttnn.generic_op(inputs, ttnn.ProgramDescriptor(kernels=programs, cbs=buffers))
    return out


def _best_id(x, weight, width, config, order, exclude=None):
    """Select locally as projection tiles arrive, then take one max per row."""
    import ttnn

    n = x.shape[2]
    if not 1 <= n <= 32 or weight.tensor.dtype != ttnn.bfloat8_b or order is None:
        raise ValueError("A local winner needs a full BFP8 table, 1..32 rows and a checked softcap order")
    size = _BANKS * _LANES
    device = x.device()
    partial = ttnn.allocate_tensor_on_device(ttnn.Shape([size, 64]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                              device, ttnn.L1_MEMORY_CONFIG)
    _tile(x, weight, width, config, out=partial, order=order, exclude=exclude)
    return _finish_winners(partial, n)


def _finish_winners(partial, n):
    import ttnn
    from .worker_grid import row_major_workers

    device = partial.device()
    size = partial.shape[0]
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([n, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         device, ttnn.DRAM_MEMORY_CONFIG)
    coords, cores = row_major_workers(device.compute_with_storage_grid_size().x, n, grouped=True)
    ct = [size, *ttnn.TensorAccessorArgs(partial).get_compile_time_args(),
          *ttnn.TensorAccessorArgs(out).get_compile_time_args()]
    args = [(c, [partial.buffer_address(), out.buffer_address(), i]) for i, c in enumerate(coords)]
    program = ttnn.KernelDescriptor(kernel_source=str(_ROOT / "vocabulary/winner_reduce.cpp"), core_ranges=cores,
                                    config=ttnn.ReaderConfigDescriptor(), runtime_args=args, compile_time_args=ct)
    cb = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=256 * size)
    buf = ttnn.CBDescriptor(core_ranges=cores, total_size=256 * size, format_descriptors=[cb])
    ttnn.generic_op([partial, out], ttnn.ProgramDescriptor(kernels=[program], cbs=[buf]))
    return out
