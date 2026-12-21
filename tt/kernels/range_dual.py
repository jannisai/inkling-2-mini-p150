"""Original routed matrix multiplication on interleaved BFP8 expert weights."""
import os

import ttnn
from .worker_grid import kernel_path, row_major_workers


def prefetch(swiglu, streamed_tokens=None):
    """INKLING_EXPERT_PREFETCH: whether a projection loads the next expert's weights while it multiplies by the
    current one's. "1" (or "all") for both projections, "down" for the down projection only. Each data-movement
    core keeps two weight slots of its half of K instead of one: it reads a run's weights with their own NoC
    transaction id, hands them to the compute core when the run's first block arrives, and at once starts the next
    run's reads into the other slot; the compute core keeps a run's weights for all of its blocks and frees them
    when the next run starts. Without it a core reads a run's weights, then multiplies, then reads the next run's
    (round 16 on the card: about 0.97 ms of reading plus 0.53 ms a thousand tokens of products a gate/up call, one
    after the other). The products and their order are the same. The fused gate/up needs a strip of at most 12
    tiles to fit both slots (tt/experts/routed.py takes 12 then).

    Round 43 fixes the inverse-route read race seen in round 17. "auto" is
    restricted to the two measured winning gate/up buckets, with inverse
    routing enabled. Keep experimental full sweeps explicitly opt-in."""
    mode = os.getenv("INKLING_EXPERT_PREFETCH", "0")
    if mode == "auto":
        return swiglu and streamed_tokens in (1024, 2048)
    if mode in ("1", "all") and os.getenv("INKLING_EXPERT_PREFETCH_GATE_UP") != "1":
        raise ValueError("Use auto for the measured buckets or set INKLING_EXPERT_PREFETCH_GATE_UP=1 "
                         "to benchmark gate/up prefetch at every length.")
    return mode in ("1", "all") or (mode == "down" and not swiglu)


def _gate_early(x, banks):
    """Use the input token count. Padded expert rows include repeated routes."""
    early = os.getenv("INKLING_GATE_EARLY", "0")
    if early == "long":
        early = "2" if banks and x.shape[0] in (4096, 4224, 8192) else "0"
    if early not in ("0", "1", "2"):
        raise ValueError("INKLING_GATE_EARLY accepts 0 (standard), 1 (release), 2 (pipeline) or long")
    return early


def project(x, weights, labels, strip=8, *, active, penalty=4, swiglu=False, row_major=False, row_workspace=None, sources=None, burst=False, local=False, stripe=0):
    """Multiply each contiguous 32-row activation block by its labeled expert matrix.

    Each core processes consecutive blocks over one strip of output columns.
    A weight strip stays in L1 between consecutive blocks with the same label.
    """
    if not 0 <= penalty <= 64:
        raise ValueError("Expert transition cost must be in [0, 64] row groups")
    if row_major and swiglu:
        raise ValueError("Row-major output requires a down projection")
    assert strip in (8,12,18,24)
    if swiglu and weights.dtype != ttnn.bfloat4_b and strip != 12:
        raise ValueError("Non-compact fused gates require twelve output tiles per strip")
    # One physical bank carries three consecutive tiles per K row.
    # Four workers cover all 72 columns by reading two banks apiece.
    mode = os.getenv("INKLING_GATE_BANKS", "0") if swiglu else "0"
    if mode not in ("0", "mix", "long", "auto"):
        raise ValueError("INKLING_GATE_BANKS accepts 0, mix, long or auto")
    if mode in ("long", "auto"):
        # Keep strip and explicit prefetch overrides, including the second
        # weight slot at 1024 and 2048. Only use paired banks on tested sizes.
        sizes = (4096, 4224, 8192) if mode == "long" else (128, 512, 4096, 4224, 8192)
        if (x.shape[0] not in sizes or strip != 24 or prefetch(True, x.shape[0])
                or os.getenv("INKLING_EXPERT_PROBE", "0") != "0"):
            mode = "0"
    banks = (mode != "0" and burst and sources is not None and weights.dtype == ttnn.bfloat4_b
             and tuple(weights.shape)[-2:] == (2304, 2304) and x.device().dram_grid_size().x == 8
             and os.getenv("INKLING_GATE_PAIR") != "1")
    if banks:
        strip = 18
    sub = 3 if banks else (8 if strip in (8,24) else 6)
    rows, width = x.shape[0], x.shape[1]
    output_width = weights.shape[-1]
    if sources is not None:
        if not swiglu or x.layout != ttnn.ROW_MAJOR_LAYOUT or sources.shape[-1] != 32:
            raise ValueError("Input streaming requires row-major activations and an inverse route plan")
        rows = sources.shape[0] * 32
    groups = rows // 32
    wave = labels.shape[-1]
    if (rows % 32 or width % 32 or weights.shape[-2] != width or strip < 1 or strip > 24
            or output_width % (32 * strip) or labels.shape[0] * wave != groups):
        raise ValueError("Incompatible routed rows, weight strip or label dimensions")
    # Gate and up retain BF16 partials. Only the packed nonlinear result
    # can use a shorter wire format between our two expert projections.
    fmt = os.getenv("INKLING_PROMPT_EXPERT_HIDDEN", "0") if banks else "0"
    if fmt not in ("0", "bfp8", "expand"):
        raise ValueError("Expected INKLING_PROMPT_EXPERT_HIDDEN=0, bfp8 or expand")
    compact = (banks and fmt != "0" and not row_major and not local and not stripe
               and row_workspace is None and (x.shape[0] in (4096, 4224, 8192)
               or (x.shape[0] == 128 and os.getenv("INKLING_EXPERT_BANDS"))))
    out_dtype = ttnn.bfloat8_b if compact else ttnn.bfloat16
    packed_input = (not swiglu and x.dtype == ttnn.bfloat8_b and sources is None and width == 1152
                    and weights.dtype == ttnn.bfloat4_b and burst and x.memory_config() == ttnn.DRAM_MEMORY_CONFIG)
    if (weights.dtype not in (ttnn.bfloat8_b, ttnn.bfloat4_b)
            or (x.dtype != ttnn.bfloat16 and not packed_input) or labels.dtype != ttnn.uint16
            or (sources is None and x.layout != ttnn.TILE_LAYOUT) or weights.layout != ttnn.TILE_LAYOUT
            or labels.layout != ttnn.ROW_MAJOR_LAYOUT):
        raise ValueError("Expected supported BF16 or compact expert inputs, tiled block-float weights and row-major UINT16 labels")

    device = x.device()
    if stripe and (stripe not in (2,3,4,5,6) or swiglu or not row_major or row_workspace is not None
                   or sources is not None or local or output_width != 2304):
        raise ValueError("Split storage requires row-major expert output")
    # The down projection can store the DRAM rows in smaller independent
    # spans. A full-pool server may have ample free bytes but no 230 MiB
    # contiguous allocation after the residuals and draft taps.
    spans = 4 if (stripe == 4 and rows == 2176 * 32
                  and os.getenv("INKLING_DOWN_FOUR_SPANS") == "1") else 1
    if row_workspace is not None:
        if (not row_major or swiglu or tuple(row_workspace.shape)!=(rows,output_width)
                or row_workspace.layout!=ttnn.TILE_LAYOUT or row_workspace.dtype!=ttnn.bfloat16):
            raise ValueError("Packed row output needs a shape-matched tile workspace")
        output = row_workspace
    else:
        fast_rows = -(-rows // stripe) if stripe else 0
        if stripe:
            fast = ttnn.allocate_tensor_on_device((fast_rows, output_width), ttnn.bfloat16,
                                                 ttnn.ROW_MAJOR_LAYOUT, device, ttnn.L1_MEMORY_CONFIG)
        span_rows = (rows - fast_rows) // spans
        output = ttnn.allocate_tensor_on_device(ttnn.Shape((span_rows, output_width//2 if swiglu else output_width)), out_dtype,
                                                ttnn.ROW_MAJOR_LAYOUT if row_major else ttnn.TILE_LAYOUT, device,
                                                ttnn.L1_MEMORY_CONFIG if local else ttnn.DRAM_MEMORY_CONFIG)
    extra = [ttnn.empty_like(output) for _ in range(spans - 1)]
    kt, nt = width // 32, output_width // 32
    assert kt % 2 == 0
    half = kt // 2
    grid = device.compute_with_storage_grid_size()
    strips = nt // strip
    bands = min(groups, grid.x * grid.y // strips)
    if os.getenv("INKLING_EXPERT_BANDS"):            # simulator checks only: fewer bands, several runs in each
        bands = min(bands, int(os.getenv("INKLING_EXPERT_BANDS")))
    slots = 2 if not banks and prefetch(swiglu, x.shape[0] if sources is not None else None) else 1
    probe = os.getenv("INKLING_EXPERT_PROBE", "0")         # expert_compute_probe.py only: wrong results on purpose
    if probe not in ("0", "1", "2", "3", "4"):
        raise ValueError("INKLING_EXPERT_PROBE must be 0 to 4")
    if slots == 2 and swiglu and strip > 12:
        raise ValueError("Prefetched gate/up weights need a strip of at most 12 tiles (two slots in L1)")
    if bands == 0:
        raise ValueError("One output-column strip per core exceeds this worker grid")
    coords, cores = row_major_workers(grid.x, bands * strips)
    share_rows = os.getenv("INKLING_SHARE_EXPERT_ROWS") == "1" and strips > 1 and (sources is None or os.getenv("INKLING_SHARE_INVERSE") == "1")
    physical = [device.worker_core_from_logical_core(c) for c in coords] if share_rows else []
    readers, computes, writers = [], [], []
    for i, coord in enumerate(coords):
        band, column = divmod(i, strips)
        first, end = band * groups // bands, (band + 1) * groups // bands
        readers.append((coord, [x.buffer_address(), weights.buffer_address(), labels.buffer_address(),
                                first, end, column * (strip//2 if swiglu else strip)]))
        readers[-1][1].extend([active.buffer_address(),band])
        computes.append((coord, [end - first]))
        writers.append((coord, readers[-1][1] + [output.buffer_address()]))
        if stripe:
            writers[-1][1].append(fast.buffer_address())
            writers[-1][1].extend(t.buffer_address() for t in extra)
        if sources is not None:
            readers[-1][1].append(sources.buffer_address())
        if share_rows:
            peers=physical[band*strips:(band+1)*strips]
            readers[-1][1].extend([column,*[value for peer in peers for value in (peer.x,peer.y)]])

    def accessor(tensor):
        return list(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())

    activation = os.getenv("INKLING_PROMPT_ACTIVATION", "0")
    direct = swiglu and (activation == "1" or (
        activation == "long" and sources is not None and x.shape[0] >= 2048
        and (strip == 24 or banks) and weights.dtype == ttnn.bfloat4_b))

    poly = os.getenv("INKLING_GATE_POLY", "0") if direct else "0"
    if poly not in ("0","1","2"):
        raise ValueError("Choose 0, 1 or 2 for the gate approximation")
    identity = os.getenv("INKLING_GATE_IDENTITY", "0") if direct else "0"
    if identity not in ("0", "1", "2", "3", "4", "5", "6", "7"):
        raise ValueError("Gate identity modes are 0 through 7")
    if identity in ("2", "3"):
        poly = "1" if identity == "2" else "2"
    early = _gate_early(x, banks) if swiglu and sources is not None and slots == 1 else "0"
    twins = banks and identity == "4" and os.getenv("INKLING_GATE_TWO_TILES") == "1"
    roll = os.getenv("INKLING_GATE_ROLL", "0") if banks and early == "2" else "0"
    if roll not in ("0", "1", "2", "6"):
        raise ValueError("Choose 0 (off), 1, 2 or 6 panels per transfer")
    local_input = swiglu and sources is not None and x.memory_config() == ttnn.L1_MEMORY_CONFIG
    # When padding starts the writer is finished with its private label
    # array. At 8K those pages fit one zero tile and free the last 2 KiB.
    reclaim = local_input and groups * 2 >= 2048

    def kernel(name, config, constants, runtime):
        if swiglu and name == "matmul.cpp":
            name = "../fused_dual/matmul.cpp"
        return ttnn.KernelDescriptor(kernel_source=kernel_path(__file__, name), core_ranges=cores,
                                     config=config, compile_time_args=constants, runtime_args=runtime,
                                     defines=([("INK_STRIPE_ROWS", str(stripe))] if stripe else []) +
                                             ([("INK_DOWN_SPAN", str(span_rows))] if extra else []) +
                                             ([("INK_PAD_LABELS","1")] if reclaim else []) +
                                             ([("INK_BANK_PAIRS","1")] if banks else []) +
                                             ([("INK_GATE_SPAN",roll)] if roll != "0" else []) +
                                             ([("INK_GATE_EARLY",early)] if early != "0" else []) +
                                             ([("INK_DIRECT_ACTIVATION","1")] if direct else []) +
                                             ([("INK_TWO_ACTIVATIONS", "1")] if twins else []) +
                                             ([("INK_GATE_IDENTITY", identity)] if identity != "0" else []) +
                                             ([("INK_TANH_RATIONAL", poly)] if poly != "0" else []) +
                                             ([("BURST_WEIGHT","1")] if burst else []) + [("INK_BANK_READ",str(int(sources is None and os.getenv("INKLING_BANK_READ") == "1"))),("INK_STREAM_INPUT", str(int(sources is not None))), ("INK_INPUT_TOKENS",str(x.shape[0])),("INK_GATE_PAIR",str(int(swiglu and os.getenv("INKLING_GATE_PAIR") == "1"))),("INK_RAW_PAGES",str(int(row_workspace is not None))),("INK_SHARE_ROWS",str(strips if share_rows else 0)),("INK_DOWN_ROW",str(int(row_major))),("INK_PREFETCH",str(int(slots == 2))),("INK_PROBE",probe),("COUNT_CB", "8" if swiglu else "4"), ("BANDS",str(bands)),("GROUPS",str(groups)),("PENALTY",str(penalty))] + ([("FUSED_SWIGLU","1")] if swiglu else []) + ([("OUTPUT_SIDE","1")] if isinstance(config,ttnn.WriterConfigDescriptor) else []))

    config = ttnn.ComputeConfigDescriptor()
    compact_lofi = weights.dtype == ttnn.bfloat4_b and os.getenv("INKLING_EXPERT_BFP4_LOFI") == "1"
    config.math_fidelity = ttnn.MathFidelity.LoFi if compact_lofi else ttnn.MathFidelity.HiFi2
    config.math_approx_mode = False
    config.fp32_dest_acc_en = True
    config.dst_full_sync_en = not banks and strip > 4
    reader_args = [kt, nt, strip, wave] + accessor(x) + accessor(weights) + accessor(labels) + accessor(active)
    kernels = [
        kernel("reader.cpp", ttnn.ReaderConfigDescriptor(), reader_args + ([] if sources is None else accessor(sources)), readers),
        kernel("matmul.cpp", config, [kt, strip,sub], computes),
        kernel("reader.cpp", ttnn.WriterConfigDescriptor(), reader_args + accessor(output) + (accessor(fast) if stripe else []), writers),
    ]

    def cb(index, pages, dtype, size):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size)
        return ttnn.CBDescriptor(total_size=pages * size, core_ranges=cores, format_descriptors=[fmt])

    weight_bytes = 1088 if weights.dtype == ttnn.bfloat8_b else 576
    activation_tiles = kt if sources is not None or (swiglu and strip == 24) else 2 * kt
    # Gate/up publishes only the activated half-strip. With early release
    # the writer retires group i before handing the compute core the
    # second weight half for i+1. One slot for the activated row suffices.
    out_tiles = 2 * strip
    if local_input:
        out_tiles = strip // 2 if early == "2" else strip
    buffers = [cb(0, activation_tiles, x.dtype, 1088 if packed_input else 2048),
               cb(1, slots * half * strip, weights.dtype, weight_bytes),
               cb(2,64 if row_major else out_tiles,out_dtype,strip*64 if row_major else (1088 if compact else 2048)), cb(3, 1, ttnn.uint32, groups * 2 + 32)]
    buffers.extend([cb(5, slots * half * strip, weights.dtype, weight_bytes),cb(6, 1, ttnn.uint32, groups * 2 + 32)])
    if slots == 2:
        buffers.append(cb(12, 1, ttnn.uint32, (groups * 4 + 31) // 32 * 32))     # a run starts at this block: 1
    if swiglu:
        buffers.append(cb(4,strip,ttnn.bfloat16,2048))
        buffers.append(cb(8,1,ttnn.uint32,4096))
        if not reclaim:
            buffers.append(cb(7,1,ttnn.bfloat16,2048))
    else:
        buffers.append(cb(4,1,ttnn.uint32,4096))
        buffers.append(cb(7,1,ttnn.bfloat16,2048))
    if sources is not None:
        buffers.extend([cb(9, kt, ttnn.bfloat16, 2048), cb(10, 1, ttnn.uint32, 128),
                        cb(11, 1, ttnn.bfloat16, width*2)])
    ttnn.generic_op([x, weights, labels, active, output] + ([fast] if stripe else []) + extra + ([] if sources is None else [sources]), ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers, semaphores=([ttnn.SemaphoreDescriptor(i,ttnn.CoreType.WORKER,cores,0) for i in (0,1)] if share_rows else [])))
    if compact and fmt == "expand":
        return ttnn.typecast(output, ttnn.bfloat16)
    return (output, fast, *extra) if stripe else output
