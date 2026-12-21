"""Logical-to-physical global KV pages for the banded prefill reader."""
import os
from pathlib import Path

import torch
import ttnn


ENTRIES_PER_STICK = 64


def device_map(pages, zero_page, device):
    """Unassigned trailing pages read the permanent zero page, including speculative padded tiles."""
    page_ids = torch.as_tensor(pages, dtype=torch.int64).reshape(-1)
    if not len(page_ids) or torch.any((page_ids < -1) | (page_ids >= zero_page)):
        raise ValueError("A prompt page must belong to the physical KV pool")
    page_ids = torch.where(page_ids < 0, zero_page, page_ids)
    padded = torch.nn.functional.pad(page_ids, (0, -len(page_ids) % ENTRIES_PER_STICK), value=zero_page)
    return ttnn.from_torch(padded.int().reshape(-1, ENTRIES_PER_STICK), device=device,
                           dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)


def bind_page_map(desc, page_map, *, zero_page, physical_pages):
    """Supply one reader-owned SRAM stick for indirection. Keep all attention math unchanged."""
    # max_num_blocks is the number of scheduler pages. The next one
    # stays zero. Physical storage may also contain per-slot scratch.
    if not 0 < zero_page < physical_pages:
        raise ValueError("The global KV pool needs a dedicated zero page")
    if page_map.shape[-1] != ENTRIES_PER_STICK or page_map.dtype != ttnn.int32:
        raise ValueError("Unexpected physical page map format")
    kernels = list(desc.kernels)
    reader, = [kernel for kernel in kernels if Path(kernel.kernel_source).name == "reader.cpp"]
    used = {fmt.buffer_index for cb in desc.cbs for fmt in cb.format_descriptors}
    scratch = next((idx for idx in range(32) if idx not in used), None)
    if scratch is None:
        raise ValueError("No free circular buffer for the global KV page map")
    reader.defines = [*reader.defines,
                      ("INK_PAGE_MAP_CB", str(scratch)),
                      ("INK_MAP_ENTRIES", str(ENTRIES_PER_STICK)),
                      ("INK_MAP_ZERO_PAGE", str(zero_page)),
                      ("INK_MAP_CT_ARG", str(len(reader.compile_time_args))),
                      ("INK_MAP_RT_ARG", str(len(reader.common_runtime_args)))]
    if os.getenv("INKLING_PREFILL_MAP_HOLD") == "1":
        reader.defines = [*reader.defines, ("INK_MAP_HOLD", "1")]
    accessor = ttnn.TensorAccessorArgs(page_map)
    reader.compile_time_args = [*reader.compile_time_args, *accessor.get_compile_time_args()]
    reader.common_runtime_args = [*reader.common_runtime_args, page_map.buffer_address(), page_map.shape[0]]
    size = 4 * ENTRIES_PER_STICK
    fmt = ttnn.CBFormatDescriptor(buffer_index=scratch, data_format=ttnn.int32, page_size=size)
    desc.cbs = [*desc.cbs, ttnn.CBDescriptor(total_size=size, core_ranges=reader.core_ranges,
                                              format_descriptors=[fmt])]
    desc.kernels = kernels
