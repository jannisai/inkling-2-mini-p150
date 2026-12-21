"""Exact RMS-norm of one [1,1,1,D] float32 row as ONE device program (ttnn.generic_op + the kernels in rownorm/).

    y = x * rsqrt(mean(x^2) + eps) [* weight]

Replaces the reference chain in tt/attention/operations.py (mul, mean, add, rsqrt, mul [, mul]: 5-6 programs) for
the decode-shaped case. The numerics follow that chain, not ttnn.rms_norm: float32 in Dest, SFPU arithmetic only.

Input and output:
  * x is [1,1,1,D] float32, TILE_LAYOUT, interleaved (DRAM or L1), D a multiple of 32 and at most 4096.
  * one core runs the whole program.
  * output is a fresh [1,1,1,D] float32 tensor (or the caller's `out`); only tile row 0 is written.
"""
import os
import struct

import numpy as np

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rownorm")

CB_X, CB_W, CB_STAT, CB_OUT = 0, 1, 2, 3
TILE_BYTES = 32 * 32 * 4
# Length of the per-CB unpack mode vector. tt-metal main accepts any length >= the arch's CB count (64 on Blackhole).
NUM_CBS = int(os.environ.get("ROWNORM_NUM_CBS", "64"))


def _vector_unpack_mode(ttnn):
    """`ttnn.VectorUnpackToDestMode` on main; on older builds the class exists but is not re-exported at the top level
    (found at `ttnn._ttnn.program_descriptor.VectorUnpackToDestMode`, e.g. the p150 container's tt-metal)."""
    cls = getattr(ttnn, "VectorUnpackToDestMode", None)
    if cls is None:   # returns None when neither location has it, so the card test's preflight can report it
        cls = getattr(getattr(getattr(ttnn, "_ttnn", None), "program_descriptor", None), "VectorUnpackToDestMode", None)
    return cls


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def n_dense_tiles(D):
    """Tiles the kernels use for a D-long row: the row is cut into D/16 pieces of 16 values, 64 pieces per tile."""
    return (D // 16 + 63) // 64


def dense_positions(D):
    """Where value i of a row sits once the row is stored densely in a [32, 32*n] tile-layout tensor.

    Returns (n_tiles, rows, cols): put value i at [rows[i], cols[i]] of a [32, 32*n_tiles] array and the tile-layout
    bytes of that array are the row's values in order, piece c (values 16c..16c+15) at byte 64*c. This is the layout
    reader.cpp builds for x on the device, so a weight stored this way lines up with it element for element.

    Tile memory order is face 0 (rows 0-15, cols 0-15), face 1 (rows 0-15, cols 16-31), face 2 (rows 16-31,
    cols 0-15), face 3 (rows 16-31, cols 16-31), each face row-major.
    """
    assert D % 32 == 0, "rownorm: D must be a multiple of 32"
    i = np.arange(D)
    piece, k = i // 16, i % 16
    tile, p = piece // 64, piece % 64
    face, face_row = p // 16, p % 16
    rows = face_row + 16 * (face // 2)
    cols = 32 * tile + k + 16 * (face % 2)
    return n_dense_tiles(D), rows, cols


def dense_weight(weight):
    """[D] float32 values -> [1, 1, 32, 32*n] float32 array in the dense arrangement, zero elsewhere."""
    w = np.asarray(weight, dtype=np.float32).reshape(-1)
    n, rows, cols = dense_positions(w.shape[0])
    out = np.zeros((1, 1, 32, 32 * n), dtype=np.float32)
    out[0, 0, rows, cols] = w
    return out


def piece_banks(tensor):
    """DRAM banks an interleaved tile tensor is spread over, for the kernels' bank-wise piece loops: tiles t and
    t + banks lie one page apart on the same bank. 0 for any other placement (the kernels then address each piece on
    its own); they also check the layout themselves before relying on it."""
    import ttnn
    memory = tensor.memory_config()
    if memory.buffer_type != ttnn.BufferType.DRAM or memory.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return 0
    grid = tensor.device().dram_grid_size()
    return grid.x * grid.y


def output_memory(x, dtype, *, weighted):
    import ttnn
    put_bf16 = dtype == ttnn.bfloat16 and os.getenv("INKLING_NORM_ROW_L1") == "1"
    put_state = dtype == ttnn.float32 and not weighted and os.getenv("INKLING_UNWEIGHTED_ROW_L1") == "1"
    if x.shape[-1] == 2304 and (put_bf16 or put_state):
        return ttnn.L1_MEMORY_CONFIG
    return x.memory_config()


class RowNorm:
    """rms-norm of a [1,1,1,D] float32 row in one program. weight: optional [D] values (torch tensor or array).
    io_only=True builds the profiling variant that returns x unchanged."""

    def __init__(self, mesh_device, D, eps, weight=None, core=(0, 0), io_only=False, *, keep_dest=None):
        import torch
        import ttnn

        assert D % 32 == 0 and n_dense_tiles(D) <= 4, f"rownorm: unsupported row length {D}"
        self.device, self.D, self.eps = mesh_device, D, float(eps)
        self.n = n_dense_tiles(D)
        self.weighted = weight is not None
        c = ttnn.CoreCoord(*core)
        self.core, self.cores = core, ttnn.CoreRangeSet([ttnn.CoreRange(c, c)])
        self.w = None
        if self.weighted:
            w = weight.detach().float().cpu().numpy() if hasattr(weight, "detach") else weight
            self.w = ttnn.from_torch(torch.from_numpy(dense_weight(w)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                     device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.defines = [("ROWNORM_WEIGHTED", "1")] if self.weighted else []
        requested = os.getenv("INKLING_ROWNORM_KEEP_DEST") == "1" if keep_dest is None else keep_dest
        self.keep_dest = bool(requested and self.n <= 3 and not io_only)
        if self.keep_dest:
            self.defines.append(("ROWNORM_KEEP_DEST", "1"))
        self._split_input = D >= 1024 and os.getenv("INKLING_ROWNORM_SPLIT_INPUT") == "1"
        self._can_share_io = D >= 1024 and not io_only
        if D % 1024 and os.getenv("INKLING_ROWNORM_DMA_TAIL") == "1":
            self.defines.append(("ROWNORM_DMA_TAIL", "1"))
        if io_only:   # profiling: gather, pass through Dest, scatter; output == input (see compute.cpp)
            assert not self.weighted, "rownorm: io_only is an unweighted profiling variant"
            self.defines.append(("ROWNORM_IO_ONLY", "1"))
        self.cbs = [self._cb(ttnn, CB_X, self.n), self._cb(ttnn, CB_STAT, 1), self._cb(ttnn, CB_OUT, self.n)]
        if self.weighted:
            self.cbs.append(self._cb(ttnn, CB_W, self.n))

        self.bf16_cbs = [cb for i, cb in enumerate(self.cbs) if i != 2]
        self.bf16_cbs.append(self._cb(ttnn, CB_OUT, self.n, ttnn.bfloat16))

        cfg = ttnn.ComputeConfigDescriptor()
        cfg.math_fidelity = ttnn.MathFidelity.HiFi4
        cfg.math_approx_mode = False          # exact rsqrt
        cfg.fp32_dest_acc_en = True           # Dest holds float32
        modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
        modes[CB_X] = modes[CB_W] = ttnn.UnpackToDestMode.UnpackToDestFp32   # unpack straight into Dest, all 32 bits
        cfg.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)
        self.compute_cfg = cfg

    @property
    def fast_io(self):
        """INKLING_ROWNORM_FAST_IO=1, read at every call so that one model load can run both forms: the two
        data-movement processors share the input and the output pieces and address them bank by bank
        (rownorm/reader.cpp). It includes the split input."""
        return self._can_share_io and os.getenv("INKLING_ROWNORM_FAST_IO") == "1"

    @property
    def split_input(self):
        return self._split_input or self.fast_io

    def io_defines(self):
        return ([("INKLING_BAND_SCALE", "1")] if os.getenv("INKLING_LIVE_SCALES") == "1" else []) + \
               ([("ROWNORM_SPLIT_INPUT", "1")] if self.split_input else []) + \
               ([("ROWNORM_FAST_IO", "1")] if self.fast_io else [])

    def _cb(self, ttnn, index, n_tiles, dtype=None):
        page_size = 2048 if dtype == ttnn.bfloat16 else TILE_BYTES
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype or ttnn.float32, page_size=page_size)
        return ttnn.CBDescriptor(total_size=n_tiles * page_size, core_ranges=self.cores, format_descriptors=[fmt])

    def _check(self, ttnn, x):
        assert tuple(x.shape) == (1, 1, 1, self.D), f"rownorm: expected [1,1,1,{self.D}], got {tuple(x.shape)}"
        assert x.dtype == ttnn.float32 and x.layout == ttnn.TILE_LAYOUT, "rownorm: x must be float32, TILE_LAYOUT"
        assert x.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, "rownorm: x must be interleaved"

    def _writer_args(self, ttnn, x, out):
        constants = [CB_OUT, self.D, *ttnn.TensorAccessorArgs(out).get_compile_time_args()]
        runtime = [out.buffer_address()]
        if self.split_input:
            constants.extend([CB_X, *ttnn.TensorAccessorArgs(x).get_compile_time_args()])
            runtime.append(x.buffer_address())
        if self.fast_io:
            constants.extend([piece_banks(x), piece_banks(out)])
        return constants, runtime

    def _reader_tail(self, ttnn, x, out):
        """What the reader kernel needs to write its half of the result (ROWNORM_FAST_IO)."""
        if not self.fast_io:
            return []
        return [piece_banks(x), CB_OUT, piece_banks(out), *ttnn.TensorAccessorArgs(out).get_compile_time_args()]

    def _semaphores(self, ttnn, cores):
        if self.split_input:
            return [ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, cores, 0)]
        return []

    def descriptor(self, x, out):
        import ttnn

        rt = lambda *args: self._rt(ttnn, list(args))
        reader_cta = [CB_X, CB_W, self.D] + list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        reader_rta = [x.buffer_address(), 0]
        if self.weighted:
            reader_cta += list(ttnn.TensorAccessorArgs(self.w).get_compile_time_args())
            reader_rta[1] = self.w.buffer_address()
        reader_cta += self._reader_tail(ttnn, x, out)
        if self.fast_io:
            reader_rta.append(out.buffer_address())
        bf16 = out.dtype == ttnn.bfloat16
        defines = self.defines + self.io_defines() + ([("ROWNORM_BF16", "1")] if bf16 else [])
        writer_cta, writer_rta = self._writer_args(ttnn, x, out)
        compute_cta = [CB_X, CB_W, CB_STAT, CB_OUT, self.n, f32_bits(1.0 / self.D), f32_bits(self.eps)]
        FILE = ttnn.KernelDescriptor.SourceType.FILE_PATH
        reader = ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KDIR, "reader.cpp"), source_type=FILE, core_ranges=self.cores,
            compile_time_args=reader_cta, defines=defines, runtime_args=rt(*reader_rta),
            config=ttnn.ReaderConfigDescriptor())
        writer = ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KDIR, "writer.cpp"), source_type=FILE, core_ranges=self.cores,
            compile_time_args=writer_cta, defines=defines, runtime_args=rt(*writer_rta),
            config=ttnn.WriterConfigDescriptor())
        compute = ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KDIR, "compute.cpp"), source_type=FILE, core_ranges=self.cores,
            compile_time_args=compute_cta, defines=defines, runtime_args=[], config=self.compute_cfg)
        return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=self._semaphores(ttnn, self.cores), cbs=self.bf16_cbs if bf16 else self.cbs)

    def _rt(self, ttnn, args):
        r = ttnn.RuntimeArgs()
        r[self.core[0]][self.core[1]] = args
        return r

    def __call__(self, x, out=None, *, out_dtype=None):
        import ttnn

        self._check(ttnn, x)
        if out is None:
            dtype = out_dtype or x.dtype
            memory = output_memory(x, dtype, weighted=self.weighted)
            out = ttnn.allocate_tensor_on_device(x.shape, dtype, ttnn.TILE_LAYOUT, self.device, memory)
        io = [x, self.w, out] if self.weighted else [x, out]
        return ttnn.generic_op(io, self.descriptor(x, out))


def normalize_many(rows, norms, out_dtype):
    """Run independent single-row normalizations on distinct cores of one program."""
    import ttnn

    if not rows or len(rows) != len(norms):
        raise ValueError("Expected one normalization per row")
    memory = rows[0].memory_config()
    if any(row.memory_config() != memory for row in rows):
        # TensorAccessor's source bank type is a compile-time property shared by
        # every core in this descriptor. Keep foreign layouts on their own descriptor.
        return [norm(row, out_dtype=out_dtype) for row, norm in zip(rows, norms)]
    op = norms[0]
    if any(norm.keep_dest != op.keep_dest or norm.io_defines() != op.io_defines() for norm in norms):
        return [norm(row, out_dtype=out_dtype) for row, norm in zip(rows, norms)]
    first = rows[0]
    if any(n.D != op.D or n.eps != op.eps or n.weighted != op.weighted for n in norms):
        raise ValueError("Grouped rows need identical geometry and normalization type")
    device = first.device()
    width = device.compute_with_storage_grid_size().x
    from .worker_grid import decode_workers
    coords, cores = decode_workers(width, len(rows))
    outputs = [ttnn.allocate_tensor_on_device(r.shape, out_dtype, ttnn.TILE_LAYOUT, device, output_memory(r, out_dtype, weighted=op.weighted)) for r in rows]
    def accessor(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    reader_args = [CB_X, CB_W, op.D, *accessor(first)]
    if op.weighted:
        reader_args += accessor(op.w)
    reader_args += op._reader_tail(ttnn, first, outputs[0])
    defines = op.defines + op.io_defines() + ([("ROWNORM_BF16","1")] if out_dtype==ttnn.bfloat16 else [])
    def kernel(file, cfg, const, run):
        return ttnn.KernelDescriptor(kernel_source=os.path.join(_KDIR,file), core_ranges=cores,config=cfg,
                                     compile_time_args=const,runtime_args=run,defines=defines)
    writer_args, _ = op._writer_args(ttnn, first, outputs[0])
    writer_runtime = [(c, [out.buffer_address(), row.buffer_address()] if op.split_input else [out.buffer_address()])
                      for c, row, out in zip(coords, rows, outputs)]
    kernels = [kernel("reader.cpp",ttnn.ReaderConfigDescriptor(),reader_args,
                      [(c,[r.buffer_address(),n.w.buffer_address() if n.weighted else 0]+([o.buffer_address()] if op.fast_io else []))
                       for c,r,n,o in zip(coords,rows,norms,outputs)]),
               kernel("writer.cpp",ttnn.WriterConfigDescriptor(),writer_args,writer_runtime),
               kernel("compute.cpp",op.compute_cfg,[CB_X,CB_W,CB_STAT,CB_OUT,op.n,f32_bits(1/op.D),f32_bits(op.eps)],[])]
    specs = [(CB_X,op.n,ttnn.float32),(CB_STAT,1,ttnn.float32),(CB_OUT,op.n,out_dtype)]
    if op.weighted:
        specs.append((CB_W,op.n,ttnn.float32))
    buffers=[]
    for idx,pages,dtype in specs:
        size=2048 if dtype==ttnn.bfloat16 else 4096
        fmt=ttnn.CBFormatDescriptor(buffer_index=idx,data_format=dtype,page_size=size)
        buffers.append(ttnn.CBDescriptor(total_size=pages*size,core_ranges=cores,format_descriptors=[fmt]))
    tensors=[*rows, *([n.w for n in norms] if op.weighted else []), *outputs]
    ttnn.generic_op(tensors,ttnn.ProgramDescriptor(kernels=kernels,cbs=buffers,semaphores=op._semaphores(ttnn, cores)))
    return outputs
