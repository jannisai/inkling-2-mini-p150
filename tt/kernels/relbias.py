# SPDX-License-Identifier: MIT
"""The attention mask of one decode step, mask[1,1,H,s], from the relative heads and the position, as ONE device
program per layer visit.

    d = pos - t                                    for every key slot t of the cache (s slots)
    0 <= d < E:   mask[h, t] = bias(h, d) * scale, as bf16      bias(h, d) = sum_k R[h,k] * P[k,d]
    otherwise :   mask[h, t] = masked   when the key is hidden: t > pos, or (sliding layers) d >= E
                  mask[h, t] = 0        on full-attention layers for d >= E (visible, no bias)

    R      [1,1,H,16] tile-layout interleaved: the clipped relative heads of this token
    pos    int32 row-major, one element: the persistent position input of the decode trace
    table  the tensor made by `table_tensor(proj)`: P with reversed columns, [1,1,16,E]
    scale  1 / attention scale (sqrt(head_dim)): the attention op adds the mask BEFORE its own scale
    masked -300.0, as the op chain writes

It replaces, per visit: the table matmul (rel @ proj), the gather (rl @ one-hot, a matmul that reads s * E float32
values), mul, add; and per step the ops that build the one-hot and the validity rows. The gather is where the cost
of the old chain grew with the cache length.

How: tt/kernels/relbias/window.h. The table is stored with reversed columns, so the 32 slots of an output tile read
a 32-column window of it that only shifts with the position. The reader copies that window into a tile, the matmul
unit multiplies it with R, and a 1.0 column appended to R adds the mask row inside the same product. One 32-slot
tile per core for up to 110 tiles (3,520 slots), contiguous ranges of tiles per core beyond that.

Two forms, chosen by `heads`:

  "f32"   float32 R and table, mask = bf16( bias * scale ). This is the arithmetic of the op chain: float32 heads
          into the matmul unit at the same fidelity (HiFi3), the scale in float32, one rounding at the end. The
          matmul unit reads a float32 operand at 11 significant bits (the TF32 source-register format, see
          tt-llk cunpack_common.h); the heads are cut to that in both. What differs: the op chain's gather is a
          second matmul, which cuts the bias to 11 bits as well (up to 1e-3 relative); this form keeps the
          float32 sum. And the last op may break exact ties differently. Meant as the like-for-like replacement.
  "bf16"  bf16 R and table, mask = bf16( bf16(bias) * scale ). R is rounded by the head program and the bias is
          rounded before the scale. The reference port's notes name R after the clip among the points where the
          HF model, run in bf16, rounds (its docs/model.md, "Cast points"), and its fused attention kernel
          rounds the bias to bf16 before adding it (docs/attention.md, "Scores"); the op chain rounds at
          neither. Each product fits the unit at HiFi4, and this definition takes the 16-term sum to be exact
          as well. This is a deliberate change of numerics at the level of a bf16 step on R: about 1% on
          attention weights where the bias is large. It can only be judged by the paired gate.

"""
import os
import struct

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "relbias")
CB_A, CB_B, CB_SCRATCH, CB_OUT = range(4)
K_ROWS = 16                      # values per head in R = rows of the table
SLIDING, FULL = 0, 1
HEADS = ("f32", "bf16")          # the two forms of the program (module docstring)


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _f32(v):
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def bf16_bits(v):
    """float -> bfloat16 bits, round to nearest even (what torch's .bfloat16() does)."""
    x = f32_bits(v)
    return ((x + 0x7fff + ((x >> 16) & 1)) >> 16) & 0xffff


def bf16_value(bits):
    return struct.unpack("<f", struct.pack("<I", (bits & 0xffff) << 16))[0]


def mask_pre(scale, masked=-300.0):
    """The bf16 value m with bf16(m * scale) == masked, chosen so that the product is far from a rounding boundary
    (the device multiplies in float32 and may be one unit in the last place off). Returns its bits, or None when
    there is no such value."""
    target = bf16_bits(masked)
    if bf16_value(target) != masked:
        return None                                              # the hidden-slot value itself must be a bf16 value
    centre = bf16_bits(masked / scale)
    best = None
    for bits in (centre - 1, centre, centre + 1):
        prod = _f32(bf16_value(bits) * _f32(scale))
        # both float32 neighbours of the product must round to the target as well
        ok = all(bf16_bits(struct.unpack("<f", struct.pack("<I", f32_bits(prod) + k))[0]) == target for k in (-2, -1, 0, 1, 2))
        if ok and (best is None or abs(prod - masked) < abs(best[1] - masked)):
            best = (bits, prod)
    return None if best is None else best[0]


def table_host(proj):
    """proj: torch [K_ROWS, E] (the model's relative table P). Returns the float32 torch tensor [1,1,16,E] with
    T[k, c] = P[k, E-1-c]."""
    import torch
    p = proj.detach().float()
    assert p.dim() == 2 and p.shape[0] == K_ROWS and p.shape[1] % 32 == 0, f"relbias: unsupported table {tuple(p.shape)}"
    return torch.flip(p, dims=[1]).reshape(1, 1, K_ROWS, p.shape[1]).contiguous()


def table_tensor(mesh_device, proj, heads="f32"):
    """The device tensor the program reads (tile layout, DRAM; float32 or bf16 like the heads)."""
    import ttnn
    assert heads in HEADS
    return ttnn.from_torch(table_host(proj), dtype=ttnn.float32 if heads == "f32" else ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def supported(mesh_device, H, d_rel, E, s, scale, proj=None, masked=-300.0, heads="f32"):
    """Shapes and values the program takes; the caller keeps the op chain for everything else."""
    if heads not in HEADS:
        return False
    if not (1 <= H <= 32 and d_rel == K_ROWS and E >= 32 and E % 32 == 0 and s >= 32 and s % 32 == 0):
        return False
    if mask_pre(scale, masked) is None:
        return False
    if proj is not None:
        import torch
        p = proj.detach().float()
        if tuple(p.shape) != (K_ROWS, E):
            return False
        if heads == "bf16" and not torch.equal(p, p.bfloat16().float()):
            return False                                         # a lossy bf16 copy would change the bias
    return True


class RelBias:
    """Descriptors only (no device memory). One object per (heads, extent, slots, layer type, scale, form)."""

    def __init__(self, mesh_device, H, E, s, sliding, scale, masked=-300.0, heads="f32", *, relative_window=False):
        import ttnn

        assert supported(mesh_device, H, K_ROWS, E, s, scale, masked=masked, heads=heads), \
            f"relbias: unsupported H={H}, E={E}, s={s}, scale={scale}, heads={heads}"
        self.device, self.H, self.E, self.s = mesh_device, H, E, s
        self.mode = SLIDING if sliding else FULL
        self.f32 = heads == "f32"
        self.dtype = ttnn.float32 if self.f32 else ttnn.bfloat16          # of R, the table and the operand tiles
        pre = mask_pre(scale, masked)                                      # bf16 bits; the same value as float32 bits
        self.scale_bits, self.mask_bits = f32_bits(scale), (pre << 16) if self.f32 else pre
        self.defines = [("RELBIAS_F32", "1")] if self.f32 else []
        self.relative_window = relative_window
        self.window = None
        if (not sliding and s >= max(8192, E + 64) and os.getenv("INKLING_LONG_MASK_WINDOW") == "1"):
            self.window = RelBias(mesh_device, H, E, E+32, False, scale, masked, heads, relative_window=True)
        self.hidden_bf16 = bf16_bits(masked)
        self.compute_defines = []                                          # Optional diagnostics, see with_compute_define
        grid = mesh_device.compute_with_storage_grid_size()
        self.grid_x = grid.x
        self.n_tiles = s // 32
        self.n_cores = min(self.n_tiles, grid.x * grid.y)
        coords = [(t % self.grid_x, t // self.grid_x) for t in range(self.n_cores)]
        spans = []                                              # row runs, then rectangles (as rowproj.py)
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
        bf16_tile = 32 * 32 * 2
        tile = 32 * 32 * (4 if self.f32 else 2)                           # an operand tile
        cb = lambda index, pages, page, dtype: ttnn.CBDescriptor(  # noqa: E731
            total_size=pages * page, core_ranges=self.cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)])
        # B and the output hold two tiles, so a core with several tiles reads ahead of its matmul. The scratch
        # buffer (two pages, used by the reader alone) takes the position word and two half tiles of the table:
        # 64 bytes + one tile.
        self.cbs = [cb(CB_A, 1, tile, self.dtype), cb(CB_B, 2, tile, self.dtype), cb(CB_SCRATCH, 2, tile, self.dtype),
                    cb(CB_OUT, 2, bf16_tile, ttnn.bfloat16)]
        cfg = ttnn.ComputeConfigDescriptor()
        # float32 form: the fidelity of the port's matmul_ck(), so the products are those of the table matmul it
        # replaces. bf16 form: HiFi4, exact products of bf16 operands.
        cfg.math_fidelity = ttnn.MathFidelity.HiFi3 if self.f32 else ttnn.MathFidelity.HiFi4
        cfg.math_approx_mode = False
        cfg.fp32_dest_acc_en = True
        cfg.dst_full_sync_en = True                                        # as rowproj: Dest is read after every product
        # Every buffer goes to the matmul unit's source registers (no direct copy into Dest), stated explicitly as
        # in the other launchers.
        from .rowproj import _vector_unpack_mode
        cfg.unpack_to_dest_mode = _vector_unpack_mode(ttnn)([ttnn.UnpackToDestMode.Default] * 64)
        self.compute_cfg = cfg

    def fits(self, r, pos, table):
        import ttnn

        operand = lambda t: t.layout == ttnn.TILE_LAYOUT and t.dtype == self.dtype and \
            t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED  # noqa: E731
        one = 1
        for n in pos.shape:
            one *= n
        return (tuple(r.shape) == (1, 1, self.H, K_ROWS) and operand(r) and
                tuple(table.shape) == (1, 1, K_ROWS, self.E) and operand(table) and
                one == 1 and pos.dtype == ttnn.int32 and pos.layout == ttnn.ROW_MAJOR_LAYOUT)

    def descriptor(self, r, pos, table, out):
        import ttnn

        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        FILE = ttnn.KernelDescriptor.SourceType.FILE_PATH
        src = lambda name: os.path.join(_KDIR, name)  # noqa: E731
        shape = [self.n_tiles, self.n_cores, self.grid_x]
        reader = ttnn.KernelDescriptor(
            kernel_source=src("reader.cpp"), source_type=FILE, core_ranges=self.cores,
            compile_time_args=[CB_A, CB_B, CB_SCRATCH, self.H, self.E, *shape, self.mode, self.mask_bits] + acc(r) + acc(pos) + acc(table),
            common_runtime_args=[r.buffer_address(), pos.buffer_address(), table.buffer_address()],
            defines=self.defines + ([("RELBIAS_LOCAL_POSITION","1")] if self.relative_window else []),
            config=ttnn.ReaderConfigDescriptor())
        writer = ttnn.KernelDescriptor(
            kernel_source=src("writer.cpp"), source_type=FILE, core_ranges=self.cores,
            compile_time_args=[CB_OUT, *shape] + acc(out), common_runtime_args=[out.buffer_address()],
            defines=self.defines, config=ttnn.WriterConfigDescriptor())
        compute = ttnn.KernelDescriptor(
            kernel_source=src("compute.cpp"), source_type=FILE, core_ranges=self.cores,
            compile_time_args=[CB_A, CB_B, CB_OUT, *shape, self.scale_bits], defines=self.defines + self.compute_defines,
            config=self.compute_cfg)
        return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=self.cbs)

    def expand(self, local, pos, out):
        import ttnn

        def accessor(tensor):
            return list(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())

        tile_bytes = 2048
        scratch = ttnn.CBDescriptor(total_size=4*tile_bytes, core_ranges=self.cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=tile_bytes)])
        writer = ttnn.KernelDescriptor(kernel_source=os.path.join(_KDIR, "expand.cpp"), core_ranges=self.cores,
            compile_time_args=[self.H, self.E//32, self.n_tiles, self.n_cores, self.grid_x, self.hidden_bf16,
                               *accessor(local), *accessor(pos), *accessor(out)],
            common_runtime_args=[local.buffer_address(), pos.buffer_address(), out.buffer_address()],
            config=ttnn.WriterConfigDescriptor())
        ttnn.generic_op([local,pos,out], ttnn.ProgramDescriptor(kernels=[writer],cbs=[scratch]))

    def with_compute_define(self, name):
        """The same program with one more define on its compute kernel. Only for the card test's "state" check,
        which builds compute.cpp in its two test forms (RELBIAS_TEST_*, see that file); the model never calls
        this."""
        import copy
        other = copy.copy(self)
        other.compute_defines = self.compute_defines + [(name, "1")]
        return other

    def __call__(self, r, pos, table):
        import ttnn

        assert self.fits(r, pos, table), \
            f"relbias: expected R [1,1,{self.H},{K_ROWS}] {self.dtype}, a one-element int32 row-major position and the table " \
            f"[1,1,{K_ROWS},{self.E}] {self.dtype}, got {tuple(r.shape)} {r.dtype}, {tuple(pos.shape)} {pos.dtype}, {tuple(table.shape)} {table.dtype}"
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape((1, 1, self.H, self.s)), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG)
        if self.window is None:
            ttnn.generic_op([r, pos, table, out], self.descriptor(r, pos, table, out))
        else:
            local = self.window(r, pos, table)
            self.expand(local, pos, out)
        return out


_CACHE = {}


def get(mesh_device, H, E, s, sliding, scale, masked=-300.0, heads="f32"):
    """One RelBias per configuration and device: the object holds only descriptors, so sharing is free."""
    key = (id(mesh_device), H, E, s, bool(sliding), f32_bits(scale), f32_bits(masked), heads, os.getenv("INKLING_LONG_MASK_WINDOW") == "1")
    if key not in _CACHE:
        _CACHE[key] = RelBias(mesh_device, H, E, s, sliding, scale, masked, heads)
    return _CACHE[key]
