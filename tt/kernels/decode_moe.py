"""Device-only gathers and weighted reduction for eight single-row routed experts."""
import os
from pathlib import Path

import ttnn

from .worker_grid import decode_workers, row_major_workers


_DIR = Path(__file__).with_suffix("")


def _buffer(i, size, dtype, cores):
    page = 2048 if dtype == ttnn.bfloat16 else 4096
    fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=page)
    return ttnn.CBDescriptor(total_size=size*page, core_ranges=cores, format_descriptors=[fmt])


def _args(*tensors):
    return [v for tensor in tensors for v in ttnn.TensorAccessorArgs(tensor).get_compile_time_args()]


def _kernel(path, cores, config, constants, runs, common=None, defines=()):
    return ttnn.KernelDescriptor(kernel_source=str(path), core_ranges=cores, config=config,
                                 compile_time_args=constants, runtime_args=[] if common else runs,
                                 common_runtime_args=common or [],
                                 defines=([("INK_SUM_COMMON", "1")] if common else []) + list(defines))


def selected(scores, indices):
    device = scores.device()
    gains = ttnn.allocate_tensor_on_device(indices.shape,ttnn.float32,ttnn.TILE_LAYOUT,device,ttnn.DRAM_MEMORY_CONFIG)
    ids = ttnn.allocate_tensor_on_device(indices.shape,ttnn.uint16,ttnn.ROW_MAJOR_LAYOUT,device,ttnn.DRAM_MEMORY_CONFIG)
    inputs = [scores, indices, ids, gains]
    coord = ttnn.CoreCoord(0,0)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(coord,coord)])
    k = _kernel(_DIR/'gather.cpp',cores,ttnn.ReaderConfigDescriptor(),_args(*inputs),
                [(coord,[t.buffer_address() for t in inputs])])
    ttnn.generic_op(inputs,ttnn.ProgramDescriptor(kernels=[k],cbs=[_buffer(0,2,ttnn.uint32,cores)]))
    return ids, gains


def combine_many(rows, gains, width, f32_out=False, *, workspace=None):
    """combine() of several requests as ONE program (INKLING_GROUP_EXPERT_COMBINE=1): request r on its own block of
    workers, each worker a run of its request's column tiles, with the same kernels and the same arithmetic per
    column as combine(). Falls back to one combine per request when the requests' tensors differ in layout."""
    R = len(rows)
    first, gain0 = rows[0], gains[0]
    strips = tuple(first.shape) == (1,1,32,1152) and width == 2304
    expected = (1,32,1152) if strips else (8,1,width)
    packed = all(os.getenv("INKLING_FACE_EXPERT_SUM") == "1" and tuple(r.shape)[-3:] == expected
                 and r.dtype == ttnn.bfloat16 and g.dtype == ttnn.float32 for r, g in zip(rows, gains))
    device = first.device()
    grid = device.compute_with_storage_grid_size()
    cols = width // 32
    per = min(cols, (grid.x * grid.y) // max(R, 1))
    if (R < 2 or not packed or per < 1 or width % 32
            or any(_args(r, g) != _args(first, gain0) for r, g in zip(rows, gains))):
        if strips:
            raise ValueError("Strip sums require a homogeneous grouped FP32 reduction")
        return [combine(r, g, width, f32_out=f32_out) for r, g in zip(rows, gains)]
    widen = f32_out
    target_dtype = ttnn.float32 if widen else ttnn.bfloat16
    threshold = int(os.getenv("INKLING_SUM_MATRIX_FROM", "0"))
    pack = 4 if strips or (0 < threshold <= R and cols % 4 == 0) else 1
    if workspace is not None:
        if (pack == 1 or len(workspace) != R
                or any(tuple(t.shape) != (1,1,1,width) or t.dtype != target_dtype
                       or t.layout != ttnn.TILE_LAYOUT or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                       or t.device() != device for t in workspace)):
            raise ValueError("Ordered reduction requires private, pre-zeroed buffers in its output format")
        outs = workspace
    else:
        outs = [ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, 1, width)), target_dtype,
                                               ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG) for _ in rows]
    groups = cols//pack
    per = min(per, groups)
    coords, cores = decode_workers(grid.x, per * R)
    coords = list(coords)
    jobs = [(coords[r*per+i], r, i*groups//per*pack, (i+1)*groups//per*pack)
            for r in range(R) for i in range(per)]
    flags = [("SUM_COLS",str(pack))] if pack > 1 else []
    io = "columns" if pack > 1 else "faces"
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    ks = [
        _kernel(_DIR / (io+"_read.cpp"), cores, ttnn.ReaderConfigDescriptor(), [cols, *_args(first, gain0)],
                [(c, [rows[r].buffer_address(), gains[r].buffer_address(), a, b]) for c, r, a, b in jobs],
                defines=flags + ([("SUM_STRIPS","1")] if strips else [])),
        _kernel(_DIR / "faces_compute.cpp", cores, cfg, [1], [(c, [(b-a)//pack]) for c, r, a, b in jobs],
                defines=flags),
        _kernel(_DIR / (io+"_write.cpp"), cores, ttnn.WriterConfigDescriptor(), [1, *_args(outs[0])],
                [(c, [outs[r].buffer_address(), a, b]) for c, r, a, b in jobs], None,
                flags + ([("WIDEN_ROW", "1")] if widen else []) + ([("KEEP_ZEROED","1")] if workspace is not None else [])),
    ]
    depth = 2 if pack > 1 else 1
    cbs = [_buffer(0, 2*depth, ttnn.bfloat16, cores), _buffer(1, 1, ttnn.uint32, cores),
           _buffer(2, depth, ttnn.bfloat16, cores)]
    if widen:
        cbs.append(_buffer(3, 1, ttnn.float32, cores))
    ttnn.generic_op([*rows, *gains, *outs], ttnn.ProgramDescriptor(kernels=ks, cbs=cbs))
    return outs


def combine(rows, gains, width, f32_out=False):
    """f32_out (packed rows only, INKLING_FACE_EXPERT_SUM=1): the output is float32 holding the bf16-rounded sums,
    the bits a typecast of the bf16 output gives, so the row chain behind needs no typecast program."""
    device = rows.device()
    packed = (os.getenv("INKLING_FACE_EXPERT_SUM") == "1"
              and tuple(rows.shape)[-3:] == (8, 1, width)
              and rows.dtype == ttnn.bfloat16 and gains.dtype == ttnn.float32)
    widen = f32_out and packed
    out = ttnn.allocate_tensor_on_device(ttnn.Shape((1,1,1,width)),ttnn.float32 if widen else ttnn.bfloat16,
                                         ttnn.TILE_LAYOUT,device,ttnn.DRAM_MEMORY_CONFIG)
    cols = width//32
    grid = device.compute_with_storage_grid_size()
    n = min(cols,grid.x*grid.y)
    shared = os.getenv("INKLING_EXPERT_SUM_DISPATCH") == "shared"
    if shared:
        _, cores = row_major_workers(grid.x, n, grouped=True)
        jobs = []
    else:
        coords, cores = decode_workers(grid.x, n)
        jobs = [(c,i*cols//n,(i+1)*cols//n) for i,c in enumerate(coords)]
    geometry = [cols, n, grid.x]
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    root = _DIR.parent
    reader = _DIR / ("faces_read.cpp" if packed else "read.cpp")
    compute = _DIR / "faces_compute.cpp" if packed else root / "routed_sum/compute.cpp"
    writer = _DIR / "faces_write.cpp" if packed else root / "expert_combine/writer.cpp"
    ks = [
        _kernel(reader,cores,ttnn.ReaderConfigDescriptor(),[cols,*_args(rows,gains)],
                [(c,[rows.buffer_address(),gains.buffer_address(),a,b]) for c,a,b in jobs],
                geometry + [rows.buffer_address(), gains.buffer_address()] if shared else None),
        _kernel(compute,cores,cfg,[1],[(c,[b-a]) for c,a,b in jobs], geometry if shared else None),
        _kernel(writer,cores,ttnn.WriterConfigDescriptor(),[1,*_args(out)],
                [(c,[out.buffer_address(),a,b]) for c,a,b in jobs],
                geometry + [out.buffer_address()] if shared else None, [("WIDEN_ROW","1")] if widen else [])]
    cbs = [_buffer(0,2 if packed else 8,ttnn.bfloat16,cores),_buffer(1,1,ttnn.uint32,cores),_buffer(2,1,ttnn.bfloat16,cores)]
    if widen:
        cbs.append(_buffer(3,1,ttnn.float32,cores))
    ttnn.generic_op([rows,gains,out],ttnn.ProgramDescriptor(kernels=ks,cbs=cbs))
    return out
