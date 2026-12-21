"""Project two to thirty-two independently routed gate/up or down rows with a single original dispatch."""
from functools import lru_cache
from pathlib import Path
import os

import ttnn

from .worker_grid import bank_workers, routed_worker_ranges, row_major_workers


def panel_memory(stage, count):
    """Scratch lives only through the next program. Keep weights in DRAM."""
    stages = os.getenv("INKLING_EXPERT_L1", "0").split("+")
    if (stage in stages or "all" in stages) and count >= int(os.getenv("INKLING_EXPERT_L1_FROM", "2")):
        return ttnn.L1_MEMORY_CONFIG
    return ttnn.DRAM_MEMORY_CONFIG


def gate_tile_rows(count, workers, *, shared, compact, gather, wide, merge):
    """Match the writer's padded pair of BF16 face rows per request."""
    if (os.getenv("INKLING_EXPERT_LOW_M") != "1" or not 2 <= count <= 4 or workers != 32
            or not shared or not compact or not gather or wide or not merge
            or os.getenv("INKLING_GATE_PARALLEL_READ") != "1"):
        return 0
    return 4 if count == 2 else 8


def four_per_tile(count):
    """Opt in only where a gate-pair producer and its packed down consumer meet."""
    return (0 < int(os.getenv("INKLING_GATE_QUADS_FROM", "0")) <= count
            and not (0 < int(os.getenv("INKLING_DOWN_PIPE_FROM", "0")) <= count
                     <= int(os.getenv("INKLING_DOWN_PIPE_TO", "32"))))


def _gather_inputs(rows):
    dev, width = rows[0].device(), rows[0].shape[-1]
    grid = dev.compute_with_storage_grid_size()
    cols = width // 32
    workers = min(cols, grid.x * grid.y)
    _, cores = row_major_workers(grid.x, workers, grouped=True)
    x = ttnn.allocate_tensor_on_device(ttnn.Shape((1,1,32,width)), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                       dev, panel_memory("input", len(rows)))
    kernel = ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix("")/"row_matrix.cpp"),
        core_ranges=cores, config=ttnn.ReaderConfigDescriptor(),
        compile_time_args=[len(rows), *ttnn.TensorAccessorArgs(x).get_compile_time_args(),
                           *ttnn.TensorAccessorArgs(rows[0]).get_compile_time_args()],
        common_runtime_args=[cols, workers, grid.x, x.buffer_address(), *(t.buffer_address() for t in rows)])
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)
    scratch = ttnn.CBDescriptor(core_ranges=cores, total_size=4096, format_descriptors=[fmt])
    ttnn.generic_op([*rows,x], ttnn.ProgramDescriptor(kernels=[kernel], cbs=[scratch]))
    return x


@lru_cache(maxsize=8)
def _striped(width, height, lanes, homes, bank_rows=False):
    """One preferred worker column for each bank pair and NoC on the P150.

    The controller order is unchanged. Spreading long transfers across the
    grid is faster on this chip than prioritizing the nearest free cell.
    """
    cells = {(x, y) for x in range(width) for y in range(height)}
    coords = []
    for lane in range(lanes):
        side = lane % 2
        for bank in range(8):
            # The 96-worker down projection can keep a whole bank row
            # together. Keep the sparse 32-worker gate placement unchanged.
            target = (8*bank + side) % width if bank_rows else 3 * (bank % 4) + side
            distance = 8 if bank_rows else 2
            y = homes[side][bank]
            point = min(cells, key=lambda p: (abs(p[0]-target)+distance*abs(p[1]-y), p[1], p[0]))
            cells.remove(point)
            coords.append(ttnn.CoreCoord(*point))
    return tuple(coords)


def route_workspace(device):
    """Gate workers publish one copy each, consumed by at most three down workers.

    A page contains 128 expert IDs and 400 words for the count, list heads
    and next links. The live list has at most 1 + 128 + 32x8 words.
    """
    return ttnn.allocate_tensor_on_device((32,528), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                          device, ttnn.L1_MEMORY_CONFIG)


def project(rows, weights, ids, *, workers=64, merge=True, shared=False, nearby=False, packed=False, bursts=1,
            gather=False, feed=False, compact=False, quads=False, panel=None, route_plan=None):
    direct = rows is None
    if direct and (panel is None or not (gather and shared) or packed):
        raise ValueError("A supplied panel may replace only the gathered gate/up input")
    count = len(ids) if packed or direct else len(rows)
    activations = [] if direct else ([rows] if packed else rows)
    if direct:
        rows = [panel] * count
    elif packed:
        rows = [rows] * count
    jobs = int(os.getenv("INKLING_STREAM_GATE_JOBS","0")) if shared else 0
    if jobs not in (0, 32):
        raise ValueError("INKLING_STREAM_GATE_JOBS takes 0 or 32")
    jobs = jobs == workers
    if not 2 <= count <= 32 or len(ids) != count or workers not in (32, 64, 96):
        raise ValueError("Expected two to thirty-two requests and 32, 64 or 96 workers")
    if bursts not in (1, 2, 3, 6):
        raise ValueError("Each request must cover a whole number of six-tile groups")
    if feed and (not packed or not merge or shared):
        raise ValueError("Pipelined down inputs require packed and merged rows")
    if quads and (not merge or not ((shared and compact) or packed)):
        raise ValueError("Four users per tile need the packed gate and matching down layout")
    wide = count > 16 or feed or quads
    if wide and not merge:
        raise ValueError("More than sixteen rows require merged expert routes")
    dev = rows[0].device()
    tensors = [weights, *activations, *ids]
    if (any(t.device() != dev for t in tensors)
            or weights.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or ids[0].memory_config() not in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)
            or any(t.memory_config() != ids[0].memory_config() for t in ids[1:])
            or any(t.memory_config() != (panel_memory("hidden", count) if packed else ttnn.DRAM_MEMORY_CONFIG)
                   for t in activations)):
        raise ValueError("Incompatible expert panel layout or devices")
    if packed and shared:
        raise ValueError("The packed activation is a down-projection input")
    width = 2304 if shared else 1152
    kt = width // 32
    if (len(weights.shape) != 4 or tuple(weights.shape)[::2] != (1, width) or weights.shape[-1] != 2304
            or not 1 <= weights.shape[1] <= 128 or weights.dtype != ttnn.bfloat4_b or weights.layout != ttnn.TILE_LAYOUT):
        raise ValueError("Expected the compact expert bank pack (the model's has 128 experts)")
    # A quad alternates half-tiles then the 32-byte phase within each half.
    packs = (count + 3) // 4 if quads else (count + 1) // 2
    expected_shape = (1, packs, 32, 1152) if packed else (1, 1 if shared else 8, 1, width)
    if direct:
        expected_shape = (1, 1, 32, width)
    for row, labels in zip(rows, ids):
        if tuple(row.shape) != expected_shape or row.layout != ttnn.TILE_LAYOUT or row.dtype != ttnn.bfloat16:
            raise ValueError("Unsupported BF16 request activation layout")
        if tuple(labels.shape) != (1, 8) or labels.dtype != ttnn.uint16 or labels.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError("Expected the on-device row of ordered, distinct top-eight expert IDs")
    grid = dev.compute_with_storage_grid_size()
    if dev.dram_grid_size().x != 8 or grid.x * grid.y < workers:
        raise ValueError("Eight DRAM banks and enough worker cores are required")
    lanes = workers // 8
    switch = "INKLING_STREAM_MAP_GATE" if shared else "INKLING_STREAM_MAP_DOWN"
    bank_rows = not shared and os.getenv(switch) == "bank_rows"
    if nearby and (bank_rows or os.getenv(switch) == "stripe") and (grid.x, grid.y) == (11, 10):
        homes = tuple(tuple(c.y for c in ttnn.get_optimal_dram_bank_to_logical_worker_assignment(dev, noc))
                      for noc in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1))
        if bank_rows and workers == 96:
            coords = _striped(grid.x, grid.y, lanes, homes, True)
        else:
            coords = _striped(grid.x, grid.y, lanes, homes)
    else:
        coords = (bank_workers(dev, grid, lanes) if nearby else
                  [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(workers)])
    cores = routed_worker_ranges(coords, True)
    # Gate/up destinations match the two-request activation tile. Down
    # destinations hold eight selections times four column pairs per 4 KiB.
    fused_gates = compact and shared
    out_shape = ((1, packs, 32, 2304) if fused_gates else
                 (1, 1, 32, 1152) if compact else (1, 8, 1, 2304))
    output_memory = panel_memory("gate" if shared else "down", count) if compact else ttnn.DRAM_MEMORY_CONFIG
    outputs = [ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                              dev, output_memory) for _ in range(1 if fused_gates else count)]
    def accessors(*values):
        return [v for t in values for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]

    src = Path(__file__).with_suffix("")
    compute = ttnn.ComputeConfigDescriptor()
    issue = os.getenv("INKLING_EXPERT_GATE_ISSUE" if shared else "INKLING_EXPERT_DOWN_ISSUE", "0")
    if issue not in ("0", "1", "2"):
        raise ValueError("Grouped expert issue takes 0, 1 or 2")
    shrink_m = gate_tile_rows(count, workers, shared=shared, compact=compact, gather=gather, wide=wide, merge=merge)
    shrink_def = [("LIVE_PANEL_M", str(shrink_m))] if shrink_m else []
    single = os.getenv("INKLING_GROUP_EXPERT_LOFI") == "1"
    compute.math_fidelity = ttnn.MathFidelity.LoFi if single else ttnn.MathFidelity.HiFi2
    compute.math_approx_mode = False
    compute.fp32_dest_acc_en = True
    # Reuse the exact existing K-order, destination accumulator and BF16 pack.
    shared_flag = [("SHARED_INPUT", "1")] if shared else []
    feed_flag = [("WRITER_FEEDS_DOWN", "1")] if feed else []
    kernels = [ttnn.KernelDescriptor(kernel_source=str(src.parent / "selected_mm" / "math.cpp"),
                                     core_ranges=cores, config=compute, compile_time_args=[kt, 3, 6],
                                     runtime_args=[(c, [0]) for c in coords], defines=[("LIVE_COUNT", "1"), *shared_flag, *feed_flag, *shrink_def])]
    reader_flags = shared_flag + feed_flag + ([("PACKED_ACTIVATIONS", "1")] if packed else [])
    plan_addr = []
    plan_access = []
    if route_plan is not None:
        if (not wide or (shared and workers!=32) or route_plan.device()!=dev
                or route_plan.dtype!=ttnn.uint32 or tuple(route_plan.shape)!=(32,528)
                or route_plan.layout!=ttnn.ROW_MAJOR_LAYOUT or route_plan.memory_config()!=ttnn.L1_MEMORY_CONFIG):
            raise ValueError("Expected 32 replicas of one wide expert plan in interleaved L1")
        reader_flags.append(("INK_PLAN_SEND" if shared else "INK_PLAN_RECEIVE","1"))
        plan_addr = [route_plan.buffer_address()]
        plan_access = accessors(route_plan)
    if panel is not None and not gather:
        raise ValueError("A shared panel requires the gathered gate/up path")
    if gather:
        if not shared:
            raise ValueError("Gathered inputs belong to the gate/up projection")
        x = _gather_inputs(rows) if panel is None else panel
        if (tuple(x.shape) != (1, 1, 32, width) or x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT
                or x.device() != dev or x.memory_config() != panel_memory("input", count)):
            raise ValueError("Mismatched gate/up input panel")
        rows = [x]*count
        tensors = [weights, x, *ids]
        reader_flags.append(("ROW_MATRIX", "1"))
        if route_plan is not None:
            # All four lanes per bank have at least one job (eight
            # distinct experts in any one row). The panel is unconditional.
            if os.getenv("INKLING_EXPERT_PANEL_EARLY", "1") == "1":
                reader_flags.append(("INK_PANEL_EARLY","1"))
            if os.getenv("INKLING_EXPERT_LINKS", "1") == "1":
                reader_flags.append(("INK_FAST_LINKS","1"))
    if issue != "0":
        reader_flags.append(("INK_EXPERT_ISSUE", issue))
    if bursts > 1:
        reader_flags.append(("NUM_BURSTS", str(bursts)))
    def addr(values):
        return [t.buffer_address() for t in values]
    write_flags = list(shared_flag + feed_flag) if wide else []
    if jobs:
        reader_flags.append(("INK_GATE_JOBS","1"))
        write_flags.append(("INK_GATE_JOBS","1"))
    if quads:
        write_flags.append(("GATE_QUADS", "1"))
        reader_flags.append(("GATE_QUADS", "1"))
    if compact:
        write_flags.append(("GATE_PAIRS" if shared else "SUM_STRIPS","1"))
    # Each row selects eight distinct experts. At most eight lanes per
    # bank guarantees a live shared-input consumer on every gate worker.
    gate_input = (shared and not wide and lanes <= 8 and gather
                  and os.getenv("INKLING_GATE_PARALLEL_READ") == "1")
    if gate_input:
        reader_flags.append(("GATE_INPUT_WRITER", "1"))
        write_flags.append(("GATE_INPUT_WRITER", str(len(outputs))))
    if os.getenv("INKLING_ROUTE_TABLE_DMA") == "1" and merge:
        if not wide:
            reader_flags.append(("ROUTE_TABLE_DMA", "1"))
        elif feed and not shared and route_plan is None:
            reader_flags.append(("INK_FAST_LINKS", "1"))
    write_access = accessors(outputs[0], rows[0]) if feed or gate_input else accessors(outputs[0])
    for side in (0, 1):
        chosen = [i for i in range(workers) if (i // 8) % 2 == side]
        subset = routed_worker_ranges([coords[i] for i in chosen], True)
        nocs = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
        reader = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=nocs[side])
        writer = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=nocs[1-side])
        rargs = [(coords[i], [weights.buffer_address(), i % 8, i // 8, *addr(rows), *addr(ids), *plan_addr]) for i in chosen]
        writer_inputs = addr(rows[:1]) if (gate_input or feed) else []
        wargs = [(coords[i], [i % 8, i // 8, *addr(outputs), *writer_inputs]) for i in chosen]
        kernels.extend((
            ttnn.KernelDescriptor(kernel_source=str(src / ("wide_read.cpp" if wide else "read.cpp")), core_ranges=subset, config=reader,
                                  compile_time_args=[count, lanes, int(merge), *accessors(rows[0], weights, ids[0]), *plan_access], runtime_args=rargs, defines=reader_flags+shrink_def),
            ttnn.KernelDescriptor(kernel_source=str(src / ("wide_write.cpp" if wide else "write.cpp")), core_ranges=subset, config=writer,
                                  compile_time_args=[count, lanes, *write_access], runtime_args=wargs, defines=write_flags+shrink_def)))
    buffers = []
    # 3: the labels, the expert table and 64-bit member masks (16 requests: 2,304 bytes); 5: the plan, a count and
    # two words a distinct expert (at most 128).
    for i, pages, dtype, size in ((0, 2 * kt if feed else kt, ttnn.bfloat16, 2048), (1, 36 * bursts if issue == "0" else 6*kt, ttnn.bfloat4_b, 576),
                                 (2, 6, ttnn.bfloat16, 2048), (3, 1, ttnn.uint32, 4096),
                                 (4, 1, ttnn.uint32, 4096), (5, 1, ttnn.uint32, 2048)):
        if shrink_m and i in (0, 2):
            size = shrink_m * 64
            tile = ttnn._ttnn.program_descriptor.TileDescriptor(shrink_m, 32)
            fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=size, tile=tile)
        else:
            fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=size)
        buffers.append(ttnn.CBDescriptor(total_size=pages * size, core_ranges=cores, format_descriptors=[fmt]))
    if wide:
        # Stage reads for the odd tile rows. CB5 holds one count, 128
        # heads and 256 links, all 32-bit. CB3 has labels and two tables.
        fmt = ttnn.CBFormatDescriptor(buffer_index=6, data_format=ttnn.bfloat16, page_size=2048)
        buffers.append(ttnn.CBDescriptor(total_size=kt * 2048, core_ranges=cores, format_descriptors=[fmt]))
    if route_plan is not None:
        tensors.append(route_plan)
    ttnn.generic_op([*tensors, *outputs], ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers))
    return outputs[0] if fused_gates else outputs
