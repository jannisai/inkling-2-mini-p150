// SPDX-License-Identifier: MIT
// One worker per input column tile. Keep the row order that the gate writer
// uses: requests 0..15 occupy the even rows and 16..31 occupy the odd ones.
#include "api/dataflow/dataflow_api.h"
#include "../worker_range.hpp"

void kernel_main() {
    constexpr uint32_t n = get_compile_time_arg_val(0);
    static_assert(n >= 2 && n <= 32);
    constexpr auto layout = TensorAccessorArgs<1>();
    constexpr auto inputs = TensorAccessorArgs<layout.next_compile_time_args_offset()>();
    const auto packed = TensorAccessor(layout, get_common_arg_val<uint32_t>(3), 2048);
    const auto work = InkWorkerRange::current();
    cb_reserve_back(0, 2);
    const uint32_t tile = get_write_ptr(0);
    for (uint32_t col = work.first; col < work.stop; ++col) {
        for (uint32_t r = 0; r < n; ++r) {
            const auto x = TensorAccessor(inputs, get_common_arg_val<uint32_t>(4+r), 2048);
            const uint64_t src = x.get_noc_addr(col);
            const uint32_t out = tile + r/16 * 2048 + (r & 8u)*128 + (r & 7u)*64;
            noc_async_read(src, out, 32);
            noc_async_read(src+512, out+512, 32);
        }
        noc_async_read_barrier();
        // The DRAM-to-SRAM alignment rule doesn't apply to a local
        // SRAM copy. Fill only the odd rows that have a second request.
        for (uint32_t r = 16; r < n; ++r) {
            const uint32_t dst = tile + (r & 8u)*128 + (r & 7u)*64;
            const uint64_t local = get_noc_addr(dst+32);
            noc_async_write(dst+2048, local, 32);
            noc_async_write(dst+2560, local+512, 32);
        }
        if constexpr (n > 16) noc_async_write_barrier();
        // Every output byte that a later scatter consumes has been written.
        // Clear inactive rows too, so repeated runs never expose scratch.
        if constexpr (n < 32) {
            for (uint32_t r = n; r < 32; ++r) {
                const uint32_t dst = tile + (r >> 4)*32 + (r & 8u)*128 + (r & 7u)*64;
                auto* zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
                for (uint32_t j = 0; j < 8; ++j) {
                    zero[j] = 0;
                    zero[128+j] = 0;
                }
            }
        }
        noc_async_write(tile, packed.get_noc_addr(col), 2048);
        noc_async_write_barrier();
    }
    cb_push_back(0, 2);
}
