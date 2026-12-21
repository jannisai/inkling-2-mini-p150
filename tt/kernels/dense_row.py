"""Single-row or small-batch projection directly from canonical BF16 interleaved weight tiles."""
from pathlib import Path

import ttnn

from .worker_grid import routed_worker_ranges


def project(rows, weights, config, *, strip, block=6, packed_width=None, stock_partials=False):
    device = rows.device()
    m, k = tuple(rows.shape)[-2:]
    if stock_partials and (block%2 or k//32<=2):
        raise ValueError("Stock partial folding requires an even K burst and at least four inner tiles")
    n = weights.shape[-1] if packed_width is None else packed_width
    banks = device.dram_grid_size().x
    group_width = 32*banks*strip
    if packed_width is not None and weights.shape[-1] != (n+group_width-1)//group_width*group_width:
        raise ValueError("Packed matrix width does not match the bank-strip layout")
    if (tuple(rows.shape)[:-2] != (1, 1) or not 1 <= m <= 8 or tuple(weights.shape)[:-2] != (1, 1)
            or weights.shape[-2] != k or k % (32 * block) or n % 32 or strip not in (1, 2, 3, 4)
            or any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT for t in (rows, weights))
            or weights.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or rows.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED):
        raise ValueError("Dense stream requires 1–8 BF16 rows and a canonical DRAM weight matrix")
    kt, nt = k // 32, n // 32
    # Each strip groups columns b, b+banks, ... . Their physical pages are contiguous in
    # the same bank even when the row stride rotates the banks (e.g. nt=205 on Blackhole).
    starts = [base + b for base in range(0, nt, strip * banks) for b in range(banks) if base + b < nt]
    grid = device.compute_with_storage_grid_size()
    if len(starts) > grid.x * grid.y:
        raise ValueError("One worker is required per output strip")
    unused = {(x, y) for x in range(grid.x) for y in range(grid.y)}
    work = [[], []]
    for direction, noc in enumerate((ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)):
        homes = ttnn.get_optimal_dram_bank_to_logical_worker_assignment(device, noc)
        for col in starts:
            if col // (strip * banks) % 2 != direction:
                continue
            home = homes[col % banks]
            xy = min(unused, key=lambda p: (abs(p[0] - home.x) + abs(p[1] - home.y), p[1], p[0]))
            unused.remove(xy)
            work[direction].append((ttnn.CoreCoord(*xy), col, min(strip, 1 + (nt - 1 - col) // banks)))
    coords = [core for group in work for core, _, _ in group]
    cores = routed_worker_ranges(coords, True)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, m, n)), ttnn.float32, ttnn.TILE_LAYOUT,
                                         device, ttnn.DRAM_MEMORY_CONFIG)
    root = Path(__file__).with_suffix("")
    def access(tensor):
        return list(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())

    math = ttnn.ComputeConfigDescriptor()
    math.math_fidelity = config.math_fidelity
    math.math_approx_mode = False
    math.fp32_dest_acc_en = True
    source = root.parent / "selected_mm" / "math.cpp"
    if stock_partials:
        from .rownorm import NUM_CBS, _vector_unpack_mode
        modes = [ttnn.UnpackToDestMode.Default]*NUM_CBS
        modes[3] = ttnn.UnpackToDestMode.UnpackToDestFp32
        math.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)
        source = root / "grouped_math.cpp"
    kernels = [ttnn.KernelDescriptor(kernel_source=str(source),
               config=math, core_ranges=cores, compile_time_args=[kt, strip, block], defines=[("SHARED_INPUT", "1")],
               runtime_args=[(core, [1]) for core in coords])]
    noc = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
    for direction, tasks in enumerate(work):
        if not tasks:
            continue
        subset = routed_worker_ranges([c for c, _, _ in tasks], True)
        reader = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=noc[direction])
        writer = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=noc[1-direction])
        kernels.append(ttnn.KernelDescriptor(kernel_source=str(root / "read.cpp"), config=reader,
                       core_ranges=subset, compile_time_args=[kt, nt, strip, block, banks, *access(weights)],
                       defines=[("PACKED_STRIPS","1")] if packed_width is not None else [],
                       runtime_args=[(c, [weights.buffer_address(), col, live]) for c, col, live in tasks]))
        kernels.append(ttnn.KernelDescriptor(kernel_source=str(root / "write.cpp"), config=writer,
                       core_ranges=subset, compile_time_args=[kt, strip, banks, m, *access(rows), *access(out)],
                       runtime_args=[(c, [rows.buffer_address(), out.buffer_address(), col, live]) for c, col, live in tasks]))
    buffers = []
    cb_specs = [(0,kt,ttnn.bfloat16,2048),(1,2*block*strip,ttnn.bfloat16,2048),(2,strip,ttnn.float32,4096)]
    if stock_partials:
        cb_specs.append((3,strip,ttnn.float32,4096))
    for idx,pages,dtype,size in cb_specs:
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=size)
        buffers.append(ttnn.CBDescriptor(core_ranges=cores, total_size=size*pages, format_descriptors=[fmt]))
    ttnn.generic_op([rows, weights, out], ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers))
    return out


def canonical(packed, width, strip, *, out=None):
    """Restore one packed matrix to the canonical layout for the stock prefill matmul."""
    device = packed.device()
    banks = device.dram_grid_size().x
    k = packed.shape[-2]
    group = 32*banks*strip
    if (tuple(packed.shape)[:-2] != (1,1) or k%32 or width%32 or strip not in (1,2,3,4)
            or packed.shape[-1] != (width+group-1)//group*group or packed.dtype != ttnn.bfloat16
            or packed.layout != ttnn.TILE_LAYOUT or packed.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
        raise ValueError("Expected a BF16 packed DRAM matrix with complete strips")
    shape = (1,1,k,width)
    if out is None:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                             ttnn.DRAM_MEMORY_CONFIG)
    if (tuple(out.shape)!=shape or out.dtype!=ttnn.bfloat16 or out.layout!=ttnn.TILE_LAYOUT
            or out.memory_config()!=ttnn.DRAM_MEMORY_CONFIG or out.device()!=device
            or out.buffer_address()==packed.buffer_address()):
        raise ValueError("Prefill scratch must be a separate canonical matrix on the same device")
    kt,nt = k//32,width//32
    grid = device.compute_with_storage_grid_size()
    pages = kt*nt
    from .worker_grid import row_major_workers
    count = min(grid.x*grid.y,pages)
    coords,cores = row_major_workers(grid.x,count,grouped=True)
    constants=[kt,nt,strip,banks]
    for t in (packed,out):
        constants.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    kernel = ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix("")/"unpack.cpp"),core_ranges=cores,
                                   config=ttnn.ReaderConfigDescriptor(),compile_time_args=constants,
                                   runtime_args=[(c,[packed.buffer_address(),out.buffer_address(),i*pages//count,
                                                     (i+1)*pages//count]) for i,c in enumerate(coords)])
    fmt = ttnn.CBFormatDescriptor(buffer_index=0,data_format=ttnn.bfloat16,page_size=2048)
    cb = ttnn.CBDescriptor(core_ranges=cores,total_size=8*2048,format_descriptors=[fmt])
    ttnn.generic_op([packed,out],ttnn.ProgramDescriptor(kernels=[kernel],cbs=[cb]))
    return out
