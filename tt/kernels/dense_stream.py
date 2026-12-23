# SPDX-License-Identifier: MIT
"""Several one-row dense projections as ONE device program, each streaming its weight in DRAM bank bursts.

    y_i = x_i @ W_i     x_i  [1,1,1,K_i] bf16 tile-layout interleaved row
                        W_i  a Packed weight: [1,1,K_i,P_i] bf16, bfp8 or bfp4 in DRAM, in the layout of pack()
                        y_i  [1,1,1,N_i] float32 tile-layout DRAM row (row 0 is written, nothing else)

Each worker owns a strip of output tiles on one DRAM bank. It reads contiguous bursts of K tiles
using the same weight layout as selected_mm. Independent projections that use the same input row
can share a launch on disjoint workers.

Kernels: dense_row/read.cpp (PACKED_STRIPS), dense_row/write.cpp and selected_mm/math.cpp. All three are original
to this repository. This launcher adds block-float weights (the reader takes the tile size from its buffer format),
several projections per program, a cached worker placement, the host-side packer and, as an option, a reader path
that keeps requests on their way ahead of the multiply (AHEAD in read.cpp).

Arithmetic: bf16 activation times weight products at the caller's math fidelity, float32 accumulation over K in
tile order. With a bf16 weight the result differs from ttnn.matmul only by the order of the float32 additions; with
a block-float weight it is the matmul on the block-float values.

Switches (read when the attention weights are built; the first two are also read per call):
    INKLING_DENSE_STREAM=1            build the packed decode weights and use them for a decode row
    INKLING_DENSE_STREAM_FORMAT       bfp8 (default), bf16 (today's weight values: only layout and program count
                                      change) or bfp4, for all four weights, or per weight: q=bfp8,k=bf16,v=bf16,out=bf16
                                      (a weight left out is bfp8). Several sets joined by "+" are all built, e.g.
                                      bfp8+bf16; a call then uses the set the variable names (the first if it
                                      still lists several), so a script can compare them on one model load.
    INKLING_DENSE_MAP_QKV, _OUT      read per call. "plain" places on the nearest free core. "split" on
                                      11 by 10 assigns one column per DRAM bank on each side with a gap between
                                      the two four-bank groups. These only affect placement, not NoC selection.
    INKLING_DENSE_STREAM_Q_STRIP      output tiles per worker for the Q bundle (default 4: 56 workers)
    INKLING_DENSE_STREAM_KV_STRIP     ... for K and for V (default 4: 8 workers each)
    INKLING_DENSE_STREAM_OUT_STRIP    ... for the output projection (default 3: 24 workers)
    INKLING_DENSE_STREAM_BLOCK        K tiles per burst (default 6)
    INKLING_FLAT_M                    1 selects local 4, 8 or 16 row tiles for one panel.
                                      0 retains 32 rows. 4, 8 and 16 select a fixed height when the rows fit.
    INKLING_DENSE_STREAM_PREBUFFER    0: room for two bursts in a worker's weight buffer, as dense_row has it.
                                      Default 1: room for the worker's whole stream (up to 640 KB), so the weights
                                      keep arriving while the activation row is still being read
    INKLING_DENSE_STREAM_AHEAD        blocks of K rows a worker has requested ahead of its multiply (1 to 15), each
                                      under its own NoC transaction id, on a request channel the kernel sets.
                                      Default 0: one burst at a time, the reader as dense_row runs it. Needs the
                                      whole stream in the buffer; a worker whose stream does not fit reads plainly
    INKLING_DENSE_STREAM_VC           request channel with AHEAD: "row" (default: the worker's row modulo 4) or 0..3
    INKLING_DENSE_STREAM_SPLIT        read per call. Default 0: the workers alternate, column group by column group,
                                      between the two NoCs for their weight stream, and read the activation row and
                                      write the output through the other one. 1: every worker streams its weight
                                      through NOC_0 and reads its activation row through NOC_1. A DRAM bank answers
                                      the requests of one NoC in the order they arrive, so in the default form the
                                      144 small reads of a worker's activation row wait behind the other workers'
                                      weight bursts (51 us of the 68 us Q+K+V program on the P150) and the multiply
                                      starts late; with 1 no weight burst shares their NoC
    INKLING_DENSE_STREAM_SPLIT_QKV    with INKLING_DENSE_STREAM_SPLIT=1, read per call: 0 keeps the alternating
    INKLING_DENSE_STREAM_SPLIT_OUT    form for the Q+K+V program, or for the output projection (default 1 each).
                                      The card step measures both programs in both forms and names the faster
"""
import os

BLOCK = int(os.environ.get("INKLING_DENSE_STREAM_BLOCK", "6"))
PREBUFFER_BYTES = 640 * 1024
_FORMATS = ("bf16", "bfp8", "bfp4")
_PARTS = ("q", "k", "v", "out")
_PLANS = {}
_COHORTS = {}
BUFFER_FALLBACKS = set()        # program shapes whose whole-stream weight buffers did not fit a worker's SRAM


def enabled():
    return os.environ.get("INKLING_DENSE_STREAM") == "1"


def parse_set(name):
    """One format set -> {q, k, v, out: format}. "bfp8" names all four; "q=bfp8,out=bf16" names some (the rest bfp8)."""
    if name in _FORMATS:
        return dict.fromkeys(_PARTS, name)
    formats = dict.fromkeys(_PARTS, "bfp8")
    for item in name.split(","):
        part, sep, fmt = item.partition("=")
        if not sep or part not in _PARTS or fmt not in _FORMATS:
            raise ValueError(f"INKLING_DENSE_STREAM_FORMAT: cannot read {name!r}; expected one of {_FORMATS} or "
                             "q=..,k=..,v=..,out=.. with those formats")
        formats[part] = fmt
    return formats


def stream_sets():
    """The format sets INKLING_DENSE_STREAM_FORMAT names, in order: [(name, {part: format}), ...]."""
    names = os.environ.get("INKLING_DENSE_STREAM_FORMAT", "bfp8").split("+")
    if len(set(names)) != len(names):
        raise ValueError("INKLING_DENSE_STREAM_FORMAT names a format set twice")
    return [(name, parse_set(name)) for name in names]


def stream_format():
    """The single format of the first set (for callers that build one weight)."""
    return stream_sets()[0][1]["q"]


def stream_strips():
    """(Q bundle, K and V, output projection) output tiles per worker."""
    strips = tuple(int(os.environ.get(f"INKLING_DENSE_STREAM_{part}_STRIP", default))
                   for part, default in (("Q", "4"), ("KV", "4"), ("OUT", "3")))
    if not all(1 <= s <= 4 for s in strips):
        raise ValueError(f"Dense stream strips must be 1 to 4 output tiles per worker, got {strips}")
    return strips


def local_tile_rows(rows, second=0):
    """Height of the activation and output tiles inside a dense projection.

    Zero selects standard 32-row tiles. Two independent panels occupy
    different faces of a full tile. Their physical offsets stay fixed.
    """
    mode = os.getenv("INKLING_FLAT_M") or "0"
    if mode not in ("0", "1", "4", "8", "16"):
        raise ValueError(f"INKLING_FLAT_M expects 0, 1, 4, 8 or 16, got {mode!r}")
    if second or rows < 2 or rows > 16:
        return 0
    if mode == "1":
        return next(n for n in (4, 8, 16) if rows <= n)
    return int(mode) if rows <= int(mode) else 0


def phase_defines(weight, fidelity):
    """Only the packed BFP4 right operand has an empty low SrcA window."""
    if os.getenv("INKLING_BFP4_PHASE02") != "1":
        return []
    import ttnn

    if weight == ttnn.bfloat4_b and fidelity == ttnn.MathFidelity.HiFi3:
        return [("INKLING_BH_PHASE02", "1")]
    return []


def stream_ahead():
    """Blocks a worker requests ahead of its multiply; 0 keeps the plain reader."""
    ahead = int(os.environ.get("INKLING_DENSE_STREAM_AHEAD", "0"))
    if not 0 <= ahead <= 15:
        raise ValueError(f"INKLING_DENSE_STREAM_AHEAD must be 0 to 15, got {ahead}")
    return ahead


def stream_split(program=None):
    """Whether every worker streams its weight through NOC_0 and reads its activation row through NOC_1.
    program: "qkv" or "out" for the attention layer's two programs, which each have a switch of their own below
    the common one; None for any other caller."""
    if os.environ.get("INKLING_DENSE_STREAM_SPLIT") != "1":
        return False
    return program is None or os.environ.get(f"INKLING_DENSE_STREAM_SPLIT_{program.upper()}", "1") != "0"


def request_channel(core, channel=None):
    """The NoC virtual channel a worker's weight requests use with AHEAD."""
    channel = os.environ.get("INKLING_DENSE_STREAM_VC", "row") if channel is None else str(channel)
    if channel == "row":
        return core.y % 4
    if channel not in ("0", "1", "2", "3"):
        raise ValueError(f"INKLING_DENSE_STREAM_VC must be row or 0 to 3, got {channel!r}")
    return int(channel)


def padded_width(n, banks, strip):
    """Columns of the packed weight: N rounded up to whole groups of `strip` tiles on each of `banks` banks."""
    group = 32 * banks * strip
    return -(-n // group) * group


def pack(weight, banks, strip):
    """[K, N] (the x @ W orientation) -> [1,1,K,P] in the bank-strip layout, zero filled up to P = padded_width.

    Interleaved DRAM puts page p on bank p % banks, and the pages of one bank are contiguous there. The logical tile
    (k, n) with n = (g * strip + j) * banks + b moves to page ((g * kt + k) * strip + j) * banks + b: for a column
    group g and a bank b, the tiles of all K rows and of the `strip` columns b, b + banks, ... follow each other on
    bank b, K-major. A worker that owns those columns reads `block` K tiles of them with one request."""
    import torch

    k, n = weight.shape
    if k % 32 or n % 32 or not 1 <= strip <= 4:
        raise ValueError(f"dense stream: cannot pack a [{k}, {n}] weight at {strip} tiles per worker")
    width = padded_width(n, banks, strip)
    if width != n:
        weight = torch.cat([weight, weight.new_zeros(k, width - n)], dim=1)
    kt, nt = k // 32, width // 32
    tiles = weight.reshape(kt, 32, nt // (banks * strip), strip, banks, 32).permute(2, 0, 3, 4, 1, 5)   # g, k, j, b, r, c
    return tiles.contiguous().reshape(kt, nt, 32, 32).transpose(1, 2).reshape(1, 1, k, width)


def unpack(packed, n, banks, strip):
    """Inverse of pack(): [.., K, P] -> [K, n]."""
    k, width = packed.shape[-2], packed.shape[-1]
    kt, nt = k // 32, width // 32
    tiles = packed.reshape(kt, 32, nt, 32).transpose(1, 2).reshape(nt // (banks * strip), kt, strip, banks, 32, 32)
    return tiles.permute(1, 4, 0, 2, 3, 5).reshape(k, width)[:, :n]


def _tile_bytes(dtype):
    import ttnn

    return {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}.get(dtype)


class Packed:
    """A device weight in the bank-strip layout, with the logical geometry the launcher needs."""

    def __init__(self, tensor, width, strip):
        import ttnn

        shape = tuple(tensor.shape)
        banks = tensor.device().dram_grid_size().x
        if (len(shape) != 4 or shape[:2] != (1, 1) or shape[2] % 32 or width % 32 or not 1 <= strip <= 4
                or shape[3] != padded_width(width, banks, strip)):
            raise ValueError(f"dense stream: {shape} is not a packed [{width} wide, {strip} tiles per worker] weight")
        if (_tile_bytes(tensor.dtype) is None or tensor.layout != ttnn.TILE_LAYOUT
                or tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
            raise ValueError("dense stream: the packed weight is a bf16, bfp8 or bfp4 tile-layout DRAM tensor")
        self.tensor, self.k, self.width, self.strip, self.banks = tensor, shape[2], width, strip, banks
        self.tile_bytes = _tile_bytes(tensor.dtype)

    @property
    def shape(self):
        """(output tiles, strip): what the worker placement depends on."""
        return self.width // 32, self.strip

    @property
    def weight_bytes(self):
        return (self.k // 32) * (self.tensor.shape[-1] // 32) * self.tile_bytes


def weight_tensor(device, weight, strip, fmt=None, cache_file_name=None):
    """weight: torch [K, N] float (x @ W orientation). Packs on the host and uploads in `fmt` (default: the switch)."""
    import ttnn

    dtype = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[fmt or stream_format()]
    packed = pack(weight, device.dram_grid_size().x, strip)
    tensor = ttnn.as_tensor(packed, device=device, dtype=dtype, layout=ttnn.TILE_LAYOUT,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG, cache_file_name=cache_file_name)
    return Packed(tensor, weight.shape[1], strip)


MAX_ROWS = 16                   # activation rows one program multiplies: the upper half of a tile


def fits(row, weight, block=None, rows=1):
    """Whether the program reads `row` for `weight`: `rows` bf16 rows (1 to 16) of the weight's K, tile layout,
    interleaved."""
    import ttnn

    return (1 <= rows <= MAX_ROWS and len(row.shape) == 4 and tuple(row.shape) == (1, 1, rows, weight.k)
            and row.dtype == ttnn.bfloat16 and row.layout == ttnn.TILE_LAYOUT
            and row.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
            and weight.k % (32 * (block or BLOCK)) == 0)


def _plan(device, shapes, split=None):
    """Workers for the projections of one program, in request order. shapes: ((output tiles, strip), ...).

    One worker per (column group, bank): it owns the columns b, b + banks, ... of its group (at most `strip`). It
    is the free core nearest to the place tt-metal names for reading that bank on the NoC it uses; successive
    column groups alternate between the two NoCs, or all use NOC_0 (split, default: the switch). Cached: the
    placement only depends on the shapes and on that choice."""
    split = stream_split() if split is None else bool(split)
    role = "QKV" if len(shapes) == 3 else "OUT"
    mapping = os.getenv("INKLING_DENSE_MAP_" + role, "plain")
    if mapping not in ("plain", "lanes", "striped", "panel", "stair", "bank", "third", "split"):
        raise ValueError("Unrecognized dense worker placement")
    key = (id(device), shapes, split, mapping)
    if key in _PLANS:
        return _PLANS[key]
    import ttnn

    from .worker_grid import routed_worker_ranges

    grid = device.compute_with_storage_grid_size()
    banks = device.dram_grid_size().x
    homes = [ttnn.get_optimal_dram_bank_to_logical_worker_assignment(device, noc)
             for noc in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)]
    unused = {(x, y) for x in range(grid.x) for y in range(grid.y)}
    needed = sum(len(_starts(nt, strip, banks)) for nt, strip in shapes)
    if needed > len(unused):
        raise ValueError(f"dense stream: {shapes} need {needed} workers, the grid has {len(unused)}")
    plan = []
    lanes = [0] * banks
    if banks != 8 or (grid.x, grid.y) != (11, 10):
        mapping = "plain"
    for nt, strip in shapes:
        directions = []
        for direction in (0, 1):
            tasks = []
            for col in _starts(nt, strip, banks):
                if (0 if split else col // (strip * banks) % 2) != direction:
                    continue
                bank = col % banks
                home = homes[direction][bank]
                lane = lanes[bank]
                lanes[bank] += 1
                tx, ty = home.x, home.y
                if mapping == "striped":
                    tx = 3*(bank%4) + (lane%2)
                elif mapping == "bank":
                    tx = bank%4 + 6*(bank//4)
                elif mapping in ("lanes", "panel", "stair", "third", "split"):
                    # Each successive strip advances along the same column.
                    tx, ty = bank, grid.y - 1 - lane
                    if mapping == "split":
                        tx = bank % 4 + 6 * (bank // 4)
                    elif mapping == "third":
                        tx += bank // 4
                    elif mapping == "panel":
                        ty = lane
                    elif mapping == "stair":
                        ty = (home.y + lane) % grid.y
                wy = 1 if mapping == "plain" else 2
                xy = min(unused, key=lambda p: (abs(p[0]-tx) + wy*abs(p[1]-ty), p[1], p[0]))
                unused.remove(xy)
                tasks.append((ttnn.CoreCoord(*xy), col, min(strip, 1 + (nt - 1 - col) // banks)))
            directions.append(tasks)
        coords = [core for tasks in directions for core, _, _ in tasks]
        plan.append((coords, routed_worker_ranges(coords, True),
                     [(tasks, routed_worker_ranges([core for core, _, _ in tasks], True) if tasks else None)
                      for tasks in directions]))
    _PLANS[key] = plan
    return plan


def _cohorts(device, plan, fan):
    """Static per-bank ranges, shared by the visits of one launch geometry."""
    import ttnn
    from .worker_grid import share_workers, routed_worker_ranges
    key = (id(plan), fan)
    if key not in _COHORTS:
        all_coords = [c for coords, _, _ in plan for c in coords]
        cores = routed_worker_ranges(all_coords, True)
        addresses = {}
        for _, _, directions in plan:
            for tasks, subset in directions:
                if tasks:
                    addresses[id(tasks)] = share_workers(device, [c for c, _, _ in tasks], subset, fan)[0]
        _COHORTS[key] = (cores, addresses)
    cores, addresses = _COHORTS[key]
    return addresses, [ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, cores, 0)]


def _starts(nt, strip, banks):
    """First output tile of every worker: one per bank in every group of strip * banks columns that has it."""
    return [base + b for base in range(0, nt, strip * banks) for b in range(banks) if base + b < nt]


def workers(shapes, banks=8):
    """Workers the projections of one program use together."""
    return sum(len(_starts(nt, strip, banks)) for nt, strip in shapes)


def weight_buffer_pages(kt, strip, block, tile_bytes, prebuffer=None):
    """Tiles a worker's weight buffer holds. The reader reserves one burst (block * strip tiles) at a time and waits
    when the buffer is full; the multiply only starts once the activation row has arrived (two small reads per K
    tile). With room for the whole stream the weights keep arriving during that wait."""
    if prebuffer is None:
        prebuffer = os.environ.get("INKLING_DENSE_STREAM_PREBUFFER", "1") == "1"
    burst = block * strip
    if not prebuffer:
        return 2 * burst
    fitting = (PREBUFFER_BYTES // tile_bytes) // burst * burst
    return max(2 * burst, min(kt * strip, fitting))


def stamp_tensor(device, shapes):
    """A zeroed record tensor for project(..., stamps=): two 64-byte records per worker (measurement only)."""
    import torch
    import ttnn

    count = 2 * workers(shapes, device.dram_grid_size().x)
    return ttnn.from_torch(torch.zeros(1, 1, count, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                           device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def stamp_layout(device, shapes, split=None):
    """Per request, its workers in record order: [(record index, (x, y), first output tile, NoC direction), ...].
    Record 2 * index is the worker's writer kernel (start, activation in, output ready, written), record
    2 * index + 1 its reader kernel (start, first block handed over, last block handed over), in clock cycles."""
    layout, index = [], 0
    for coords, cores, directions in _plan(device, shapes, split):
        rows = []
        for direction, (tasks, subset) in enumerate(directions):
            for core, col, live in tasks:
                rows.append((index, (core.x, core.y), col, direction))
                index += 1
        layout.append(rows)
    return layout


def project(pairs, config, block=None, prebuffer=None, ahead=None, channel=None, stamps=None, split=None,
            row_outputs=None, second_inputs=None, prefix=None):
    """pairs: [(rows, Packed), ...] whose inputs may be one tensor: [1,1,R,K_i] bf16 with R = 1 (a decode row) or up
    to 16 rows of independent requests, the same R for every pair. Every row is multiplied by the weight as the
    single row would be (each output row is its own sum, in the same order), and the weight is read once for all.
    config: a compute kernel config (its math fidelity is used). Returns float32 [1,1,R,N_i] in request order, or
    with row_outputs ([[R tensors] per pair], float32 [1,1,1,N_i] tile-layout DRAM, the same layout within a pair)
    row r of pair i written to row 0 of row_outputs[i][r], nothing else of those tensors, and row_outputs returned.
    Optional second_inputs sends one more 1..16-row group per projection through
    the lower two tile faces. It requires per-row output buffers. The two groups
    can have different sizes and no output is read from the gap.
    One device program. block, prebuffer, ahead, channel and split override the switches of the same names.
    stamps: a stamp_tensor() the kernels write their wall-clock records to (measurement only; changes the
    kernels' build; one row only)."""
    import ttnn

    block = block or BLOCK
    ahead = stream_ahead() if ahead is None else ahead
    rows = int(pairs[0][0].shape[-2])
    for row, weight in pairs:
        if not fits(row, weight, block, rows):
            raise ValueError(f"dense stream: expected bf16 tile-layout interleaved rows [1,1,{rows},{weight.k}] "
                             f"(1 to {MAX_ROWS} rows) with K a multiple of {32 * block}, got {tuple(row.shape)} {row.dtype}")
    more = 0
    if second_inputs is not None:
        if len(second_inputs) != len(pairs) or row_outputs is None:
            raise ValueError("A second input group needs one input per matrix and private row outputs")
        more = int(second_inputs[0].shape[-2])
        for extra, (row, weight) in zip(second_inputs, pairs):
            if (not fits(extra, weight, block, more) or extra.device() != row.device()
                    or extra.memory_config() != row.memory_config()):
                raise ValueError("The two row groups must have compatible input layouts")
    if stamps is not None and (rows != 1 or row_outputs is not None):
        raise ValueError("dense stream: stamps are for one row written to one output")
    if row_outputs is not None:
        if len(row_outputs) != len(pairs) or any(len(own) != rows+more for own in row_outputs):
            raise ValueError(f"dense stream: row_outputs needs {rows+more} tensors for each of the {len(pairs)} projections")
        for own, (_, weight) in zip(row_outputs, pairs):
            spec = own[0]
            for t in own:
                if (tuple(t.shape) != (1, 1, 1, weight.width) or t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT
                        or t.memory_config() != spec.memory_config()
                        or tuple(t.padded_shape) != tuple(spec.padded_shape)
                        or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED):
                    raise ValueError(f"dense stream: a row output must be a float32 tile row [1,1,1,{weight.width}] "
                                     "laid out like the others of its projection")
    device = pairs[0][0].device()
    plan = _plan(device, tuple(weight.shape for _, weight in pairs), split)
    root = os.path.dirname(os.path.abspath(__file__))
    read, write = os.path.join(root, "dense_row", "read.cpp"), os.path.join(root, "dense_row", "write.cpp")
    multiply = os.path.join(root, "selected_mm", "math.cpp")
    access = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    math = ttnn.ComputeConfigDescriptor()
    math.math_fidelity = config.math_fidelity
    math.math_approx_mode = False
    math.fp32_dest_acc_en = True
    nocs = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
    if prefix is not None:
        store, before = prefix
        if not (len(pairs) == 3 and split and block == 6 and not ahead and stamps is None
                and store.dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b)
                and all(w.k == 2304 and w.strip == 4 and w.tensor.dtype == store.dtype for _, w in pairs)
                and 0 < before <= 72 and before % block == 0):
            raise ValueError("A local prefix needs matching 72x4 BFP8 or BFP4 strips and the split reader")
    if row_outputs is None:
        outputs = [ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, rows, weight.width)), ttnn.float32,
                                                  ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG) for _, weight in pairs]
    else:
        outputs = [own[0] for own in row_outputs]     # the accessor's layout; the writer takes every address

    narrow_m = local_tile_rows(rows, more)
    tiny = [("INKLING_FLAT_M", str(narrow_m))] if narrow_m else []

    def program(prebuffer):
        kernels, buffers, index = [], [], 0
        mode = os.getenv("INKLING_DENSE_FAN", "0")
        if mode == "wide":
            fan = (16 if len(pairs) == 3 else 4) if more and rows + more >= 20 else 0
        else:
            fan = int(mode)
        cohorts, semaphores = _cohorts(device, plan, fan) if fan else ({}, [])
        marks = [("STAMPS", "1")] if stamps is not None else []
        if prefix is not None:
            buffers.append(ttnn.cb_descriptor_from_sharded_tensor(1, store))
        for number, ((row, weight), out, (coords, cores, directions)) in enumerate(zip(pairs, outputs, plan)):
            own = [] if row_outputs is None else [t.buffer_address() for t in row_outputs[number]]
            kt, nt, strip, packed = weight.k // 32, weight.width // 32, weight.strip, weight.tensor
            pages = weight_buffer_pages(kt, strip, block, weight.tile_bytes, prebuffer)
            # Requests ahead of the multiply need every K row's place in the buffer from the start.
            early = ahead if pages == kt * strip else 0
            # One K pass per worker: the activation stays in its buffer (SHARED_INPUT), one task.
            kernels.append(ttnn.KernelDescriptor(
                kernel_source=multiply, config=math, core_ranges=cores, compile_time_args=[kt, strip, block],
                defines=[("SHARED_INPUT", "1")] + phase_defines(packed.dtype, config.math_fidelity) + tiny,
                runtime_args=[(core, [1]) for core in coords]))
            for direction, (tasks, subset) in enumerate(directions):
                if not tasks:
                    continue
                # A worker's weight stream has its NoC; its activation read and its output write use the other.
                reader = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=nocs[direction])
                writer = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=nocs[1 - direction])
                read_args, write_args = [], []
                for task, (core, col, live) in enumerate(tasks):
                    read_args.append((core, [packed.buffer_address(), col, live]
                                      + ([request_channel(core, channel)] if early else [])))
                    second = second_inputs[number] if more else out
                    write_args.append((core, [row.buffer_address(), second.buffer_address(), col, live] + own))
                    if stamps is not None:                    # the channel's place stays, then address and record
                        read_args[-1][1].extend(([] if early else [0]) + [stamps.buffer_address(), 2 * index + 1])
                        write_args[-1][1].extend([stamps.buffer_address(), 2 * index])
                    if fan:
                        write_args[-1][1].extend(cohorts[id(tasks)][task])
                    index += 1
                extra = access(stamps) if stamps is not None else []
                kernels.append(ttnn.KernelDescriptor(
                    kernel_source=read, config=reader, core_ranges=subset,
                    compile_time_args=[kt, nt, strip, block, weight.banks, *access(packed), *extra],
                    defines=[("PACKED_STRIPS", "1")] + ([("AHEAD", str(early))] if early else []) + marks
                            + ([("LOCAL_PREFIX", str(before))]
                               if prefix is not None else []),
                    runtime_args=read_args))
                kernels.append(ttnn.KernelDescriptor(
                    kernel_source=write, config=writer, core_ranges=subset,
                    compile_time_args=[kt, strip, weight.banks, rows, *access(row), *access(out), *extra],
                    defines=marks + tiny + ([("DENSE_FAN", str(4 + len(own) + 2 * int(stamps is not None)))] if fan else [])
                    + ([("ROW_OUTPUTS", "1")] if row_outputs is not None else [])
                    + ([("SECOND_ROWS", str(more))] if more else []),
                    runtime_args=write_args))
            records = [(3, 1, ttnn.uint32, 64), (4, 1, ttnn.uint32, 64)] if stamps is not None else []
            for buffer, count, dtype, size in [(0, kt, ttnn.bfloat16, 2048), (1, pages, packed.dtype, weight.tile_bytes),
                                               (2, strip, ttnn.float32, 4096)] + records:
                if buffer == 1 and prefix is not None:
                    continue
                if narrow_m and buffer in (0, 2):
                    size = size * narrow_m // 32
                    tile = ttnn._ttnn.program_descriptor.TileDescriptor(narrow_m, 32)
                    fmt = ttnn.CBFormatDescriptor(buffer_index=buffer, data_format=dtype, page_size=size, tile=tile)
                else:
                    fmt = ttnn.CBFormatDescriptor(buffer_index=buffer, data_format=dtype, page_size=size)
                buffers.append(ttnn.CBDescriptor(core_ranges=cores, total_size=size * count, format_descriptors=[fmt]))
        return ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers, semaphores=semaphores)

    written = outputs if row_outputs is None else [t for own in row_outputs for t in own]
    tensors = ([row for row, _ in pairs] + [weight.tensor for _, weight in pairs]
               + ([store] if prefix is not None else []) + list(second_inputs or ()) + ([stamps] if stamps is not None else []) + written)
    # Whole-stream buffers are the largest thing in a worker's SRAM. Where tensors that live there leave no room
    # (tt-metal refuses the program before it runs), these shapes keep two-burst buffers from then on.
    shapes = (id(device), block, tuple((weight.shape, weight.k, weight.tile_bytes) for _, weight in pairs), rows, more)
    if prebuffer is None and shapes in BUFFER_FALLBACKS:
        prebuffer = False
    try:
        ttnn.generic_op(tensors, program(prebuffer))
    except RuntimeError as error:
        if prefix is not None or prebuffer is False or "ircular buffer" not in str(error):
            raise
        print(f"dense stream: whole-stream weight buffers do not fit beside the tensors in SRAM for {shapes[2]}; "
              "using two-burst buffers and the plain reader", flush=True)
        if prebuffer is None:
            BUFFER_FALLBACKS.add(shapes)
        ttnn.generic_op(tensors, program(False))
    return outputs if row_outputs is None else row_outputs


class AttentionStream:
    """The four decode projections of one attention layer as packed weights: q (the Q bundle), k, v, out."""

    def __init__(self, q, k, v, out):
        self.q, self.k, self.v, self.out = q, k, v, out

    @classmethod
    def build_sets(cls, device, bundle, k, v, out, cache=None, *, layer_num=None):
        """bundle, k, v, out: float tensors in the checkpoint orientation [N, K]. cache: name -> cache file or None.
        Returns {set name: AttentionStream} for every set INKLING_DENSE_STREAM_FORMAT names, in its order. Two sets
        that give a weight the same format share its tensor."""
        strips = dict(zip(_PARTS, (lambda q, kv, o: (q, kv, kv, o))(*stream_strips())))
        sources, made, sets = dict(q=bundle, k=k, v=v, out=out), {}, {}

        from ..bfp4_pack import active_pack
        pack = active_pack()

        def make(part, fmt):
            key = (part, fmt)
            if pack is not None and key not in made and fmt == "bfp4" and part in ("q", "k", "v"):
                made[key] = pack.projection(layer_num, part, strips[part], sources[part], device)
            if key not in made:
                names = dict(q="qb", k="k", v="v", out="o")
                file = cache(f"stream_{names[part]}_s{strips[part]}_{fmt}") if cache is not None else None
                made[key] = weight_tensor(device, sources[part].T.contiguous(), strips[part], fmt, file)
            return made[key]

        for name, formats in stream_sets():
            stream = sets[name] = cls(*(make(part, formats[part]) for part in _PARTS))
            for weight in (stream.q, stream.k, stream.v, stream.out):
                if weight.k % (32 * BLOCK):
                    raise ValueError(f"dense stream: K = {weight.k} is not a multiple of the {32 * BLOCK}-row burst")
        # Fail while the model is built, not in the first decode step, when the workers do not fit the grid.
        first = next(iter(sets.values()))
        for split in (False, True):
            _plan(device, (first.q.shape, first.k.shape, first.v.shape), split)
            _plan(device, (first.out.shape,), split)
        return sets

    @classmethod
    def build(cls, device, bundle, k, v, out, cache=None):
        """The first (or only) format set."""
        return next(iter(cls.build_sets(device, bundle, k, v, out, cache).values()))

    @staticmethod
    def selected(sets):
        """The set a call uses: the one INKLING_DENSE_STREAM_FORMAT names now (the first if it lists several)."""
        name = os.environ.get("INKLING_DENSE_STREAM_FORMAT", "bfp8").split("+")[0]
        if name not in sets:
            raise ValueError(f"INKLING_DENSE_STREAM_FORMAT={name!r} was not built; this model has {list(sets)}")
        return sets[name]

    @property
    def weight_bytes(self):
        return sum(w.weight_bytes for w in (self.q, self.k, self.v, self.out))

    def qkv(self, x_q, x_k, x_v, config):
        """The Q bundle row and the K and V rows of one decode token as one program, or None when an input is not
        what the program reads (the caller then keeps its own projections)."""
        pairs = [(x_q, self.q), (x_k, self.k), (x_v, self.v)]
        if not all(fits(row, weight) for row, weight in pairs):
            return None
        return project(pairs, config, split=stream_split("qkv"))

    def project_out(self, gated, config):
        if not fits(gated, self.out):
            return None
        return project([(gated, self.out)], config, split=stream_split("out"))[0]

    def qkv_rows(self, x_q, x_k, x_v, config, outputs, *, second=None, lead=None):
        """The Q bundle, K and V rows of several requests as one program: x_* [1,1,R,K] bf16 (R independent rows,
        the inputs may be one tensor), outputs = (q rows, k rows, v rows), R float32 rows each (row_rows or projection_rows). Returns
        outputs, or None when an input is not what the program reads."""
        rows = int(x_q.shape[-2])
        pairs = [(x_q, self.q), (x_k, self.k), (x_v, self.v)]
        if not all(fits(row, weight, rows=rows) for row, weight in pairs):
            return None
        return project(pairs, config, split=stream_split("qkv"), row_outputs=list(outputs), second_inputs=second,
                       prefix=lead.prefix(self) if lead else None)

    def out_rows(self, gated, config, outputs, *, second=None):
        """The output projection of several requests' gated rows [1,1,R,H*hd] bf16 into R float32 rows."""
        if not fits(gated, self.out, rows=int(gated.shape[-2])):
            return None
        return project([(gated, self.out)], config, split=stream_split("out"), row_outputs=[outputs],
                       second_inputs=[second] if second is not None else None)[0]


_ROW_BUFFERS = {}


def projection_rows(device, count, width):
    """Private FP32 output per request, all 32 columns live in every 128-byte tile.

    These addresses only live through this visit. Retaining them across
    steps would take L1 away from prefill and the other decode widths.
    """
    import ttnn

    spec = ttnn.TensorSpec(
        ttnn.Shape((1, 1, 1, width)), ttnn.float32, ttnn.TILE_LAYOUT,
        buffer_type=ttnn.BufferType.L1, tile=ttnn.Tile((1, 32)),
    )
    return [ttnn.allocate_tensor_on_device(spec, device) for _ in range(count)]


def row_rows(device, role, count, width):
    """count float32 rows [1,1,1,width] for the outputs of a several-request program, kept for the role and reused by
    every later call: zero when they are made, and the programs write row 0 only, so the rest of every tile stays
    zero. Made outside a trace capture (the first, eager step makes them); a role's rows must be read before the
    next call of the same role writes them again."""
    import torch
    import ttnn

    key = (id(device), role, width)
    rows = _ROW_BUFFERS.setdefault(key, [])
    while len(rows) < count:
        rows.append(ttnn.from_torch(torch.zeros(1, 1, 1, width), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                    pad_value=0.0, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG))
    return rows[:count]
