# SPDX-License-Identifier: MIT
"""The attention sinks of one decode step, from a projection row to the [N,1] column the attention op reads, as
ONE single-kernel device program.

    out[h, 0] = bf16(x[32 * x_tile + h] * scale)        h = 0..N-1

    x    [1,1,1,W] float32 tile-layout interleaved row; the N values start at tile x_tile (the sink part of the
         Q bundle, or a [1,1,1,N] sink projection with x_tile = 0)
    out  [N,1] bfloat16 tile-layout interleaved tensor, written in place (the attention op's persistent sink buffer)

Replaces slice + mul(1/scale, dtype=bfloat16) + reshape + assign. The program is one data-movement kernel: the
multiply and the bfloat16 rounding are integer code on the RISC-V (tt/kernels/sinkcol/scale_bf16.h), round to
nearest even, i.e. torch's (x.float() * scale).bfloat16(). The op chain it replaces multiplies on the SFPU and lets
the packer convert: the two can differ by one bfloat16 step on a value that lies on a rounding boundary.

"""
import os
import struct

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sinkcol")
CB_ROW, CB_COL = 0, 1


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


class SinkCol:
    def __init__(self, mesh_device, n, scale, core=(0, 0)):
        """n: number of values (heads), 1..32. scale: the float32 multiplier (1/attention scale for the sinks)."""
        import ttnn

        assert 1 <= n <= 32, f"sinkcol: unsupported n={n}"
        self.device, self.n, self.scale_bits = mesh_device, n, f32_bits(scale)
        c = ttnn.CoreCoord(*core)
        self.core, self.cores = core, ttnn.CoreRangeSet([ttnn.CoreRange(c, c)])
        cb = lambda index, dtype, page: ttnn.CBDescriptor(  # noqa: E731
            total_size=page, core_ranges=self.cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)])
        self.cbs = [cb(CB_ROW, ttnn.float32, 32 * 32 * 4), cb(CB_COL, ttnn.bfloat16, 32 * 32 * 2)]

    def fits(self, x, out, x_tile=0):
        import ttnn

        inter = lambda t: t.layout == ttnn.TILE_LAYOUT and \
            t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED  # noqa: E731
        return (len(x.shape) == 4 and tuple(x.shape)[:3] == (1, 1, 1) and x_tile >= 0 and
                x.shape[-1] >= 32 * x_tile + self.n and x.dtype == ttnn.float32 and inter(x) and
                tuple(out.shape) == (self.n, 1) and out.dtype == ttnn.bfloat16 and inter(out))

    def descriptor(self, x, out, x_tile=0):
        import ttnn

        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        args = ttnn.RuntimeArgs()
        args[self.core[0]][self.core[1]] = [x.buffer_address(), out.buffer_address(), x_tile]
        kernel = ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KDIR, "sinkcol.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.cores, compile_time_args=[CB_ROW, CB_COL, self.n, self.scale_bits] + acc(x) + acc(out),
            runtime_args=args, config=ttnn.WriterConfigDescriptor())
        return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=self.cbs)

    def __call__(self, x, out, x_tile=0):
        import ttnn

        assert self.fits(x, out, x_tile), \
            f"sinkcol: expected a float32 row with {self.n} values from tile {x_tile} and a [{self.n},1] bfloat16 " \
            f"output, got {tuple(x.shape)} and {tuple(out.shape)}"
        ttnn.generic_op([x, out], self.descriptor(x, out, x_tile))
        return out
