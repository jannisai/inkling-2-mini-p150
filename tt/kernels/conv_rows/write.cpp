// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
#include "../decode_conv/dispatch.hpp"
#include "layout.hpp"

inline void zero_region(uint64_t addr, uint32_t size) {
    while (size) {
        const uint32_t n = size > MEM_ZEROS_SIZE ? MEM_ZEROS_SIZE : size;
        noc_async_write(MEM_ZEROS_BASE, addr, n);
        addr += n;
        size -= n;
    }
}
void kernel_main() {
    constexpr auto oa = TensorAccessorArgs<2>();
    constexpr auto page = decltype(oa)::AlignedPageSize;
    static_assert(page == 4096 || page == 128);
    const auto range = conv_request_range();
    if constexpr (page == 4096) {
        // Clear only padding. No store overlaps the output data below.
        for (uint32_t t = 0; t < N; ++t) {
            const auto out = TensorAccessor(oa, conv_address(t));
            for (uint32_t c = range.first; c < range.stop; ++c) {
                const auto addr = out.get_noc_addr(c);
                zero_region(addr + 64, 960);
                zero_region(addr + 1088, 3008);
            }
        }
    }
    cb_wait_front(2, 1);
    const uint32_t data = get_read_ptr(2);
    for (uint32_t t = 0; t < N; ++t) {
        const auto out = TensorAccessor(oa, conv_address(t));
        for (uint32_t c = range.first; c < range.stop; ++c) {
            const auto addr = out.get_noc_addr(c);
            const uint32_t src = data + (t * C + c - range.first) * 128;
            if constexpr (page == 128) {
                noc_async_write(src, addr, 128);
            } else {
                noc_async_write(src, addr, 64);
                noc_async_write(src + 64, addr + 1024, 64);
            }
        }
    }
    noc_async_write_barrier();
    cb_pop_front(2, 1);
}
