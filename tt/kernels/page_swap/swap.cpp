// SPDX-License-Identifier: MIT
//
// page_swap: exchange the pages of pairs of interleaved DRAM tensors (tt/kernels/page_swap.py). The bytes move as
// they are, in any data format. Original to this repository.
//
// Compile-time args: 0 bytes per side of a round (the CB holds two sides), 1 items per worker (the argument list
//                    has room for this many)
// Runtime args:      0 the items this worker has, then per item five words: A's address, B's address, the page
//                    bytes, the first page, the number of pages

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t SIDE = get_compile_time_arg_val(0);
    constexpr uint32_t CB = 0;
    const uint32_t items = get_arg_val<uint32_t>(0);
    cb_reserve_back(CB, 1);
    const uint32_t side_a = get_write_ptr(CB);
#ifndef PAGE_COPY_ONLY
    const uint32_t side_b = side_a + SIDE;
#endif
    for (uint32_t item = 0; item < items; ++item) {
        const uint32_t arg = 1 + 5 * item;
        const uint32_t page = get_arg_val<uint32_t>(arg + 2);
        const InterleavedAddrGen<true> a{.bank_base_address = get_arg_val<uint32_t>(arg), .page_size = page};
        const InterleavedAddrGen<true> b{.bank_base_address = get_arg_val<uint32_t>(arg + 1), .page_size = page};
        const uint32_t first = get_arg_val<uint32_t>(arg + 3), end = first + get_arg_val<uint32_t>(arg + 4);
        const uint32_t round = SIDE / page;
        for (uint32_t p = first; p < end; p += round) {
            const uint32_t n = end - p < round ? end - p : round;
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_read(a.get_noc_addr(p + i), side_a + i * page, page);
#ifndef PAGE_COPY_ONLY
                noc_async_read(b.get_noc_addr(p + i), side_b + i * page, page);
#endif
            }
            noc_async_read_barrier();
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_write(side_a + i * page, b.get_noc_addr(p + i), page);
#ifndef PAGE_COPY_ONLY
                noc_async_write(side_b + i * page, a.get_noc_addr(p + i), page);
#endif
            }
            noc_async_write_barrier();
        }
    }
}
