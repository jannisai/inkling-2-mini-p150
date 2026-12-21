// SPDX-License-Identifier: MIT
// Original to this port. Copy a frozen prompt's global and draft tiles
// between independent storage and a new scheduler allocation.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t workers = get_compile_time_arg_val(0);
    constexpr uint32_t map_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t globals = get_compile_time_arg_val(2);
    constexpr uint32_t arrays = get_compile_time_arg_val(3);
    constexpr uint32_t tiles_per_page = 64; // 8 KV heads x 64 positions x 128 features
    constexpr uint32_t burst = 16;
    static_assert(map_bytes <= 8192 && map_bytes % 64 == 0);
    const uint32_t worker = get_arg_val<uint32_t>(0);
    const uint32_t live = get_arg_val<uint32_t>(1);
    const uint32_t slot = get_arg_val<uint32_t>(2);
    const bool restore = get_arg_val<uint32_t>(3);
    const InterleavedAddrGen<true> index{
        .bank_base_address = get_arg_val<uint32_t>(4), .page_size = map_bytes};
    cb_reserve_back(0, 1);
    const uint32_t base = get_write_ptr(0);
    const uint32_t data = base + map_bytes;
    noc_async_read(index.get_noc_addr(0), base, map_bytes);
    noc_async_read_barrier();
    auto* pages = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);

    // Rotate the first worker for every slab. Even a 4K prompt can then
    // occupy the full grid. The host has checked that the live map is
    // injective and entirely inside the scheduler's data pages.
    uint32_t part = worker;
    for (uint32_t t = 0; t < arrays; ++t) {
        const uint32_t page = get_arg_val<uint32_t>(5 + 4*t + 2);
        const uint32_t stride = get_arg_val<uint32_t>(5 + 4*t + 3);
        const InterleavedAddrGen<true> model{
            .bank_base_address = get_arg_val<uint32_t>(5 + 4*t), .page_size = page};
        const InterleavedAddrGen<true> frozen{
            .bank_base_address = get_arg_val<uint32_t>(5 + 4*t + 1), .page_size = page};
        const uint32_t limit = t < globals ? live * tiles_per_page : stride;
        while (part * tiles_per_page < limit) {
            const uint32_t packed = part * tiles_per_page;
            const uint32_t current = t < globals ? pages[part] * tiles_per_page : slot * stride + packed;
            const uint32_t count = limit-packed < tiles_per_page ? limit-packed : tiles_per_page;
            for (uint32_t first = 0; first < count; first += burst) {
                const uint32_t n = count-first < burst ? count-first : burst;
                for (uint32_t j = 0; j < n; ++j) {
                    const uint64_t src = restore ? frozen.get_noc_addr(packed+first+j)
                                                 : model.get_noc_addr(current+first+j);
                    noc_async_read(src, data+j*page, page);
                }
                noc_async_read_barrier();
                for (uint32_t j = 0; j < n; ++j) {
                    const uint64_t dst = restore ? model.get_noc_addr(current+first+j)
                                                 : frozen.get_noc_addr(packed+first+j);
                    noc_async_write(data+j*page, dst, page);
                }
                noc_async_write_barrier();
            }
            part += workers;
        }
        part -= (limit + tiles_per_page - 1) / tiles_per_page;
    }
}
