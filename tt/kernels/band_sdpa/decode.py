"""Single-row global SDPA with an explicit relative mask and a device-side upper KV bound."""
import os
from pathlib import Path

import ttnn

from .native import ink_cut


_KERNELS = str(Path(__file__).parent / "native" / "decode")


def attend(q, k, v, position, pages, mask, sink, *, scale, config, compute, relative_extent=0, skip_far=False):
    if tuple(q.shape) != (1, 1, 24, 128) or tuple(position.shape) != (1, 1) or k.shape[2] != 64:
        raise ValueError("Position-bounded decode requires the single-row Inkling global-page geometry")
    output = ttnn.allocate_tensor_on_device(q.shape, q.dtype, q.layout, q.device(), ttnn.DRAM_MEMORY_CONFIG)
    inputs = [q, k, v, position, pages, mask, sink, output]
    if skip_far and relative_extent != 1024:
        raise ValueError("The far-mask kernel is specialized for a 1024-position relative window")
    kernel_dir = str(Path(_KERNELS).with_name("decode_far")) if skip_far else _KERNELS
    descriptor = ink_cut.position_bounded_decode(*inputs, config, compute, scale, kernel_dir,
                                                  os.getenv("INKLING_DECODE_WIDE_PARTIALS") == "1", relative_extent)
    reader_options = []
    if os.getenv("INKLING_LIVE_PAGE_TABLE") == "1":
        reader_options.append(("INKLING_LIVE_PAGE_TABLE", "1"))
    burst = os.getenv("INKLING_KV_READ_BURST", "0")
    if burst != "0":
        if burst not in ("8", "16", "32"):
            raise ValueError("Global K/V read burst must be 0, 8, 16 or 32 tiles")
        reader_options.append(("INKLING_KV_READ_BURST", burst))
    if reader_options:
        kernels = list(descriptor.kernels)
        reader, = [k for k in kernels if Path(k.kernel_source).name == "reader_decode_all.cpp"]
        reader.defines = [*reader.defines, *reader_options]
        descriptor.kernels = kernels
    ttnn.generic_op(inputs, descriptor)
    return output
