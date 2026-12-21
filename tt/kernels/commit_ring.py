# SPDX-License-Identifier: MIT
"""Write a complete 17-page sliding ring from the live tail of a padded prompt."""
from pathlib import Path

import ttnn


def commit(k, v, kc, vc, start, crop):
    """Fuse the final page selection, FP32 conversion and BFP8 placement.

    Keep both the input offset and the physical origin in runtime arguments.
    Including either in a slice descriptor can invalidate a verifier trace
    when a new prompt ends a few pages earlier than the warm-up prompt.
    """
    from .rownorm import _vector_unpack_mode

    n = k.shape[-2]
    if (crop is None or start < 0 or start % 64 or n % 64 or not 1088 < n <= 8192
            or any(t.dtype != ttnn.float32 or tuple(t.shape) != (1, 8, n, 128) for t in (k, v))
            or any(t.dtype != ttnn.bfloat8_b or tuple(t.shape) != (17, 8, 64, 128) for t in (kc, vc))
            or any(t.layout != ttnn.TILE_LAYOUT or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                   for t in (k, v, kc, vc))):
        return False
    grid = k.device().compute_with_storage_grid_size()
    lo, stop = crop
    if ((grid.x, grid.y) != (11, 10) or not 0 <= lo < stop <= n
            or stop - lo != 1088 or lo % 64):
        return False
    workers = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9))])
    src = Path(__file__).with_suffix("")

    def kernel(op, cfg, compile_time, common):
        return ttnn.KernelDescriptor(kernel_source=str(src / (op + ".cpp")), core_ranges=workers,
                                     config=cfg, compile_time_args=compile_time, common_runtime_args=common)

    def cb(idx, dtype, size, count):
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=size)
        return ttnn.CBDescriptor(total_size=size * count, core_ranges=workers, format_descriptors=[fmt])

    math = ttnn.ComputeConfigDescriptor()
    if not hasattr(math, "bfp8_pack_precise"):
        return False
    math.fp32_dest_acc_en = True
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    unpack[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    math.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(unpack)
    # Match the precise packer setting used by ttnn.typecast(FP32, BFP8).
    # A default pack changed more than one in ten cached values on the P150a.
    math.bfp8_pack_precise = True
    math.math_approx_mode = False
    read = [k.buffer_address(), v.buffer_address(), lo // 64]
    write = [kc.buffer_address(), vc.buffer_address(), ((start + lo) // 64) % 17]
    kernels = [
        kernel("read", ttnn.ReaderConfigDescriptor(), [n // 8, *ttnn.TensorAccessorArgs(k).get_compile_time_args()], read),
        kernel("math", math, [], []),
        kernel("write", ttnn.WriterConfigDescriptor(), list(ttnn.TensorAccessorArgs(kc).get_compile_time_args()), write),
    ]
    cbs = [cb(0, ttnn.float32, 4096, 12), cb(16, ttnn.bfloat8_b, 1088, 12)]
    ttnn.generic_op([k, v, kc, vc], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
    return True
