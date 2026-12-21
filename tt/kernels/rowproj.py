# SPDX-License-Identifier: Apache-2.0
"""One decode projection, y[1,1,1,N] = x[1,1,1,K] @ W[1,1,K,N], as ONE device program that uses the whole grid.

    y = x @ W          x: [1,1,1,K] bf16 tile-layout interleaved row
                       W: [1,1,K,N] bf16 tile-layout interleaved (DRAM)
                       y: [1,1,1,N] float32 tile-layout interleaved row, where x lives

Why: ttnn.matmul gives one core per 32-wide N tile, so a narrow output leaves most of the 110 cores idle (K/V
projection N=1024: 32 cores, 132 GB/s; rel-bias N=384: 12 cores, 52 GB/s). Here the N tiles are shared out over
n_tiles groups of S "stripes" (cores), one K-slice each: core (n, s) computes the partial dot products of its
slice for tile n on the FPU (bf16 products, float32 accumulate), the stripes send their partial rows to the
group's leader (s = 0) and the leader adds them on the SFPU (exact float32) and writes the tile. Same arithmetic
as the port's ttnn.matmul (HiFi3, float32 accumulate) up to the order of the float32 additions: 1-2e-7 on the card.

Cost on the card (traced, p150a): K/V (32 tiles x 3 stripes) 24.5 us against 35.9; rel bias (12 x 9) 12.0 against
34.0; router (4 x 24) 11.6 against 29.4; a 32-wide output (1 x 36) 13.0 against 18.4. For N >= 2304 one stripe
per tile is the best split and the kernel is no faster than the matmul: those stay on ttnn.matmul.

Wide outputs (more N tiles than cores, e.g. the Q bundle's 205): there is nothing to split along K, so each core
computes T = ceil(n_tiles / cores) output tiles one after the other from the whole K, without stripes, partial
sends or a leader (kernel define ROWPROJ_TILES; `RowProj(..., tiles_per_core=T)` or automatically). The reader
hands the weights over one output tile at a time, so the core computes tile t while tile t+1 is being read.
This mode has a separate launch geometry for the wider projection.

Trace-safe: the leader resets the semaphore after its wait; every call allocates its output.
Not for N or K that are not multiples of 32, or other dtypes.

With INKLING_ROWPROJ_SLOT_SUM=1, stripes deliver partial rows in 256-byte blocks. The leader reads two SFPU
vectors per block and adds them in stripe order. INKLING_PROJECTION_PAIRS extends this to 2-4 individual
request rows. INKLING_ROUTER_PANEL_PAIRS does the same for up to eight live entries of a router panel.
Both use two projection rows per block and fall back to full tiles if the blocks exceed FP32 Dest capacity.

bf16_row=True (with fp32_inputs): x is a bf16 row against float32 weights (kernel define ROWPROJ_X_BF16); the
products are those of its float32 typecast.
"""
import os

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rowproj")
CB_X, CB_W, CB_PART, CB_RECV = range(4)


def _vector_unpack_mode(ttnn):
    """`ttnn.VectorUnpackToDestMode` on main; on older builds `ttnn._ttnn.program_descriptor.VectorUnpackToDestMode`."""
    cls = getattr(ttnn, "VectorUnpackToDestMode", None)
    return cls or ttnn._ttnn.program_descriptor.VectorUnpackToDestMode


def projection_rows():
    # The 64-byte DRAM alignment leaves one logical BF16 row
    # in every pair of tile rows, alternating face pairs.
    return 16 if os.getenv("INKLING_PROJECTION_ROWS") == "16" else 8


def slot_sum():
    """Whether leaders add their stripes' rows from blocks of a few receive tiles (see the module text)."""
    return os.environ.get("INKLING_ROWPROJ_SLOT_SUM") == "1"


def pick_stripes(k_tiles, n_tiles, cores, max_stripes=40):
    """Largest S that divides k_tiles, keeps n_tiles * S within the grid and the receive buffer (S float32 tiles) in L1."""
    best = 1
    for s in range(1, min(max_stripes, k_tiles, cores // n_tiles) + 1):
        if k_tiles % s == 0:
            best = s
    return best


class RowProj:
    def __init__(self, mesh_device, K, N, stripes=None, max_stripes=40, tiles_per_core=None, *, fp32_inputs=False,
                 bf16_row=False):
        """stripes: S (default: the largest that fits, see pick_stripes). n_tiles * S cores are used.
        tiles_per_core: T >= 2 selects the wide mode (one stripe, T output tiles per core); chosen automatically
        when there are more output tiles than cores."""
        import ttnn
        assert K % 32 == 0 and N % 32 == 0, "rowproj: K and N must be multiples of 32"
        self.device, self.K, self.N = mesh_device, K, N
        self.input_dtype = ttnn.float32 if fp32_inputs else ttnn.bfloat16
        # bf16_row (with fp32_inputs): x is a bf16 row against float32 weights. The unpacker turns a bf16 value into
        # the same register value as its float32 copy, so the products are those of the typecast row.
        self.x_dtype = ttnn.bfloat16 if bf16_row else self.input_dtype
        assert not bf16_row or fp32_inputs, "rowproj: a bf16 row only against float32 weights"
        grid = mesh_device.compute_with_storage_grid_size()
        self.grid_x, cores = grid.x, grid.x * grid.y
        kt, self.n_tiles = K // 32, N // 32
        self.T = tiles_per_core or (-(-self.n_tiles // cores) if self.n_tiles > cores else 1)
        if self.T > 1:
            assert stripes in (None, 1), "rowproj: several output tiles per core need one stripe per tile"
            self.S, n_cores = 1, -(-self.n_tiles // self.T)
            assert n_cores <= cores, f"rowproj: {self.n_tiles} tiles at {self.T} per core do not fit {cores} cores"
        else:
            self.S = stripes or pick_stripes(kt, self.n_tiles, cores, max_stripes)
            assert kt % self.S == 0 and self.n_tiles * self.S <= cores, \
                f"rowproj: {self.n_tiles} tiles x {self.S} stripes do not fit {cores} cores or K tiles"
            n_cores = self.n_tiles * self.S
        self.kt = kt // self.S                                  # K tiles per stripe
        self.defines = [("ROWPROJ_TILES", str(self.T)), ("ROWPROJ_N_TILES", str(self.n_tiles))] if self.T > 1 else []
        if fp32_inputs:
            self.defines.append(("ROWPROJ_FP32", "1"))
        if bf16_row:
            self.defines.append(("ROWPROJ_X_BF16", "1"))
        coords = [(t % self.grid_x, t // self.grid_x) for t in range(n_cores)]
        spans = []                                              # row runs, then rectangles, like the reference _rects
        for x, y in sorted(coords, key=lambda c: (c[1], c[0])):
            if spans and spans[-1][2] == y and spans[-1][1] == x - 1:
                spans[-1] = (spans[-1][0], x, y)
            else:
                spans.append((x, x, y))
        rects = []
        for x0, x1, y in spans:
            if rects and rects[-1][:2] == (x0, x1) and rects[-1][3] == y - 1:
                rects[-1] = (x0, x1, rects[-1][2], y)
            else:
                rects.append((x0, x1, y, y))
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(a, c), ttnn.CoreCoord(b, d)) for a, b, c, d in rects])
        # NOC addressing needs PHYSICAL coordinates; each stripe writes into its group's leader, so the writer gets
        # every leader's physical (x, y) as common runtime args (as the reference launcher does for its group leaders).
        self.leaders = []
        for n in range(self.n_tiles if self.T == 1 else 0):     # the wide mode has no leaders
            core = mesh_device.worker_core_from_logical_core(ttnn.CoreCoord((n * self.S) % self.grid_x, (n * self.S) // self.grid_x))
            self.leaders += [core.x, core.y]
        bf16_tile, f32_tile = 32 * 32 * 2, 32 * 32 * 4
        cb = lambda index, tiles, dtype, page: ttnn.CBDescriptor(  # noqa: E731
            total_size=tiles * page, core_ranges=self.cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)])
        # Wide mode: room for the weights of two output tiles, so the reader stays one tile ahead of the compute.
        w_pages = self.kt * (2 if self.T > 1 else 1)
        input_page = f32_tile if fp32_inputs else bf16_tile
        self.cbs = [cb(CB_X, self.kt, self.x_dtype, bf16_tile if bf16_row else input_page),
                    cb(CB_W, w_pages, self.input_dtype, input_page),
                    cb(CB_PART, 1, ttnn.float32, f32_tile), cb(CB_RECV, self.S, ttnn.float32, f32_tile)]
        cfg = ttnn.ComputeConfigDescriptor()
        cfg.math_fidelity = ttnn.MathFidelity.HiFi3                       # as the port's matmul_ck(): same arithmetic as ttnn.matmul
        cfg.math_approx_mode = False
        cfg.fp32_dest_acc_en = True
        cfg.dst_full_sync_en = True                                        # see SOURCE_NOTES.md: Dest is read after every MM
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[CB_RECV] = ttnn.UnpackToDestMode.UnpackToDestFp32          # copied straight into Dest: exact
        cfg.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)
        self.compute_cfg = cfg
        self.semaphores = [ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, self.cores, 0)]

    def fits(self, x, w):
        import ttnn
        ok = lambda t, dtype: t.layout == ttnn.TILE_LAYOUT and t.dtype == dtype and \
            t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED  # noqa: E731
        return (tuple(x.shape) == (1, 1, 1, self.K) and tuple(w.shape) == (1, 1, self.K, self.N)
                and ok(x, self.x_dtype) and ok(w, self.input_dtype))

    def descriptor(self, x, w, out, second=None, *, other_requests=(), bank_burst=0, packed_spans=0,
                   router_tile=False, router_count=32):
        import ttnn
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        common = [x.buffer_address(), w.buffer_address(), out.buffer_address()]
        FILE = ttnn.KernelDescriptor.SourceType.FILE_PATH
        src = lambda name: os.path.join(_KDIR, name)  # noqa: E731
        shape = [self.kt, self.n_tiles, self.S, self.grid_x]
        split_kv = (self.input_dtype == ttnn.bfloat16 and (self.K, self.N) == (2304, 1024)
                    and os.getenv("INKLING_ROWPROJ_SPLIT_READ") == "1")
        split_router = (self.input_dtype == ttnn.float32 and (self.K, self.N) == (2304, 128)
                        and os.getenv("INKLING_ROUTER_SPLIT_READ") == "1")
        # the dynamic convolutions' taps (bf16 [2304, 32]) of several rows (decode60 round 23); one row keeps its form
        split_taps = (self.input_dtype == ttnn.bfloat16 and (self.K, self.N) == (2304, 32) and bool(other_requests)
                      and os.getenv("INKLING_ROWPROJ_SPLIT_READ") == "1")
        split_reads = second is None and self.T == 1 and (split_kv or split_router or split_taps)
        io_defines = self.defines + ([("ROWPROJ_SPLIT_READ", "1")] if split_reads else [])
        # Each 256-byte block holds two requests. Limit the number of
        # blocks to one full-sync float32 Dest. A panel has its own layout.
        groups = (2 + len(other_requests)) // 2
        packed = (other_requests and len(other_requests) < 4 and self.S * groups <= 128
                  and os.getenv("INKLING_PROJECTION_PAIRS") == "1")
        slots = []
        # The first eight live panel rows are the even rows of the upper
        # faces. Pair only the live entries, preserving the stripe order.
        router_groups = (router_count + 1) // 2
        compact_router = (router_tile and 2 <= router_count <= 8 and self.S * router_groups <= 128
                          and os.getenv("INKLING_ROUTER_PANEL_PAIRS") == "1")
        reduce_slots = slot_sum() and self.T == 1 and self.S > 1
        if reduce_slots and compact_router:
            slots = [("ROWPROJ_SLOT_SUM", "1"), ("ROWPROJ_SUM_GROUPS", str(router_groups)),
                     ("ROWPROJ_PANEL_ROWS", str(router_count))]
        elif reduce_slots and not router_tile and (not other_requests or packed):
            slots = [("ROWPROJ_SLOT_SUM", "1"), ("ROWPROJ_SUM_GROUPS", str(groups))]
        if other_requests:
            if not split_reads:
                raise ValueError("Multiple request rows require a supported split-read projection")
            io_defines.append(("ROWPROJ_REQUEST_ROWS", str(len(other_requests) + 1)))
        if not slots and len(other_requests) >= 3 and os.getenv("INKLING_PROJECTION_TILE") == "1":
            io_defines.append(("ROWPROJ_WHOLE_PARTIAL", "1"))
        if router_tile:
            if not (split_reads and split_router) or other_requests or packed_spans or bank_burst:
                raise ValueError("A router panel must use one full BF16 tile per K index")
            io_defines.append(("ROWPROJ_ROUTER_TILE", "1"))
        if packed_spans:
            if packed_spans not in (2, 4) or not split_kv or len(other_requests)+1 not in (2, 4, 8):
                raise ValueError("Packed input requires supported split BF16 K/V geometry")
            io_defines.append(("ROWPROJ_PACKED_SPANS", str(packed_spans)))
        writer_ct = [CB_PART, CB_RECV, self.S, self.grid_x] + acc(out)
        writer_rt = [common[2]]
        if split_reads:
            writer_ct += [CB_X, self.kt] + acc(x)
            writer_rt.append(common[0])
        if other_requests:
            for other_x, other_out in other_requests:
                writer_rt.extend((other_x.buffer_address(), other_out.buffer_address()))
        reader = ttnn.KernelDescriptor(
            kernel_source=src("reader.cpp"), source_type=FILE, core_ranges=self.cores,
            compile_time_args=[CB_X, CB_W, *shape] + acc(x) + acc(w), common_runtime_args=common[:2] + ([] if second is None else [second.buffer_address()]),
            defines=io_defines + slots + ([] if second is None else [("ROWPROJ_TWO_ROWS","1")])
                   + ([("ROWPROJ_STRIPE_BURST", str(bank_burst))] if bank_burst else []),
            config=ttnn.ReaderConfigDescriptor())
        writer = ttnn.KernelDescriptor(
            kernel_source=src("writer.cpp"), source_type=FILE, core_ranges=self.cores,
            compile_time_args=writer_ct, common_runtime_args=writer_rt + self.leaders,
            defines=io_defines + slots, config=ttnn.WriterConfigDescriptor())
        compute = ttnn.KernelDescriptor(
            kernel_source=src("compute.cpp"), source_type=FILE, core_ranges=self.cores,
            compile_time_args=[CB_X, CB_W, CB_PART, CB_RECV, *shape], defines=self.defines + slots,
            config=self.compute_cfg)
        return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=self.semaphores, cbs=self.cbs)

    def router_panel(self, panel, weight, count=32):
        """Project a gate/up panel. Only the first count entries in routing order are live."""
        import ttnn
        if not 2 <= count <= 32:
            raise ValueError("Expected 2 to 32 live router rows")
        if ((self.K, self.N) != (2304, 128) or self.x_dtype != ttnn.bfloat16
                or self.input_dtype != ttnn.float32 or tuple(panel.shape) != (1, 1, 32, 2304)
                or tuple(weight.shape) != (1, 1, 2304, 128) or weight.dtype != self.input_dtype
                or panel.dtype != self.x_dtype or any(t.layout != ttnn.TILE_LAYOUT or t.is_sharded()
                                                      for t in (panel, weight))):
            raise ValueError("Expected an interleaved 32-row BF16 router panel and FP32 weights")
        out = ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, 32, self.N)), ttnn.float32,
                                             ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG)
        program = self.descriptor(panel, weight, out, router_tile=True, router_count=count)
        ttnn.generic_op([panel, weight, out], program)
        return out

    def request_rows(self, rows, weight, *, bank_burst=0, packed=None, spans=4):
        """Apply one shared weight to 2–16 live rows, keeping the per-request reduction order."""
        import ttnn
        if bank_burst:
            if ((self.K, self.N, self.S) != (2304, 1024, 3) or self.input_dtype != ttnn.bfloat16
                    or self.device.dram_grid_size().x != 8 or self.kt % bank_burst or bank_burst < 1
                    or os.getenv("INKLING_ROWPROJ_SPLIT_READ") != "1"
                    or weight.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
                raise ValueError("A packed K/V projection needs a BF16 eight-bank matrix and three unchanged K stripes")
        limit = projection_rows() if packed is None and not bank_burst and self.N in (32, 128) else 8
        if not (1 if bank_burst else 2) <= len(rows) <= limit:
            raise ValueError("Unsupported number of live rows for this projection")
        memory = rows[0].memory_config()
        if not all(self.fits(row, weight) and row.memory_config() == memory for row in rows):
            raise ValueError("The request rows must match the configured projection and layout")
        shape = ttnn.Shape((1, 1, 1, self.N))
        outputs = [ttnn.allocate_tensor_on_device(shape, ttnn.float32, ttnn.TILE_LAYOUT, self.device, memory)
                   for _ in rows]
        other_requests = list(zip(rows[1:], outputs[1:]))
        if packed is None:
            program = self.descriptor(rows[0], weight, outputs[0], other_requests=other_requests, bank_burst=bank_burst)
            inputs = rows
        else:
            if (tuple(packed.shape) != (1, 1, 32, self.K) or packed.dtype != self.input_dtype
                    or packed.layout != ttnn.TILE_LAYOUT or packed.is_sharded()):
                raise ValueError("Packed rows require a canonical interleaved tile")
            program = self.descriptor(packed, weight, outputs[0], other_requests=other_requests, packed_spans=spans, bank_burst=bank_burst)
            inputs = [packed]
        ttnn.generic_op([*inputs, weight, *outputs], program)
        return outputs

    def two_rows(self, first, second, weight):
        """Project the concatenation of two normalized rows without materializing it."""
        import ttnn
        if tuple(first.shape) != (1,1,1,self.K//2) or tuple(second.shape) != tuple(first.shape):
            raise ValueError("The split input must contain two equal row vectors")
        if first.dtype != self.input_dtype or second.dtype != first.dtype or second.memory_config() != first.memory_config():
            raise ValueError("The split rows must share a dtype and memory layout")
        out = ttnn.allocate_tensor_on_device(ttnn.Shape((1,1,1,self.N)),ttnn.float32,ttnn.TILE_LAYOUT,self.device,first.memory_config())
        ttnn.generic_op([first,second,weight,out],self.descriptor(first,weight,out,second=second))
        return out

    def __call__(self, x, w):
        import ttnn
        assert self.fits(x, w), f"rowproj: expected x [1,1,1,{self.K}] and W [1,1,{self.K},{self.N}] bf16 interleaved, " \
                                f"got {tuple(x.shape)} and {tuple(w.shape)}"
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape((1, 1, 1, self.N)), ttnn.float32, ttnn.TILE_LAYOUT, self.device, x.memory_config())
        ttnn.generic_op([x, w, out], self.descriptor(x, w, out))
        return out


_CACHE = {}


def supported(mesh_device, K, N):
    """Shapes the kernel takes on this grid; callers keep ttnn.matmul for everything else."""
    grid = mesh_device.compute_with_storage_grid_size()
    return K > 0 and N > 0 and K % 32 == 0 and N % 32 == 0 and N // 32 <= grid.x * grid.y


def supported_wide(mesh_device, K, N, max_tiles_per_core=4, l1_budget=1024 * 1024):
    """Shapes of the wide mode (several output tiles per core): tile-aligned, at most max_tiles_per_core per core,
    and x plus the weights of two output tiles within l1_budget bytes of L1 per core (3 * K/32 bf16 tiles)."""
    grid = mesh_device.compute_with_storage_grid_size()
    if not (K > 0 and N > 0 and K % 32 == 0 and N % 32 == 0):
        return False
    per_core = -(-(N // 32) // (grid.x * grid.y))
    return per_core <= max_tiles_per_core and 3 * (K // 32) * 2048 <= l1_budget


def get(mesh_device, K, N):
    """One RowProj per (device, K, N). The object holds only descriptors (no device memory), so sharing is free."""
    key = (id(mesh_device), K, N)
    if key not in _CACHE:
        _CACHE[key] = RowProj(mesh_device, K, N)
    return _CACHE[key]
