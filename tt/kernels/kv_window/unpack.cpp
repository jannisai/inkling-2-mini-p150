// SPDX-License-Identifier: MIT
// Chronological gather from a 17-page BFP8 ring. K and V use separate NoCs.
// Copy whole tiles, including their exponent blocks. TTNN does the conversion.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t nx = get_compile_time_arg_val(0);
    constexpr uint32_t workers = get_compile_time_arg_val(1);
    constexpr uint32_t cb = get_compile_time_arg_val(2);
    constexpr auto a = TensorAccessorArgs<3>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr uint32_t bytes = 1088, heads = 8, pages = 16, ring = 17, per_head = 8;
    constexpr uint32_t nt = heads * pages * per_head;
    const auto src = TensorAccessor(a, get_common_arg_val<uint32_t>(0), bytes);
    const auto dst = TensorAccessor(b, get_common_arg_val<uint32_t>(1), bytes);
    const uint32_t origin = get_common_arg_val<uint32_t>(2);
    const uint32_t worker = nx * get_absolute_logical_y() + get_absolute_logical_x();
    const uint32_t base = get_write_ptr(cb);
    uint32_t slot = base;
    for (uint32_t j = worker; j < nt; j += workers) {
        const uint32_t head = j / (pages * per_head);
        const uint32_t p = origin + (j / per_head) % pages;
        const uint32_t id = ((p < ring ? p : p - ring) * heads + head) * per_head + j % per_head;
        noc_async_read<bytes>(src.get_noc_addr(id), slot, bytes);
        slot += bytes;
    }
    noc_async_read_barrier();
    slot = base;
    for (uint32_t j = worker; j < nt; j += workers) {
        noc_async_write(slot, dst.get_noc_addr(j), bytes);
        slot += bytes;
    }
    noc_async_write_barrier();
}
