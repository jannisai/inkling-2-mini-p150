// SPDX-License-Identifier: MIT
// Use every fourth row pair for another column instead of serializing
// each strip through the full eight-expert reduction.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cols = get_compile_time_arg_val(0);
    constexpr auto aa = TensorAccessorArgs<1>();
    constexpr auto ga = TensorAccessorArgs<aa.next_compile_time_args_offset()>();
    const auto rows = TensorAccessor(aa,get_arg_val<uint32_t>(0),2048);
    const auto gamma = TensorAccessor(ga,get_arg_val<uint32_t>(1),4096);
    const auto begin = get_arg_val<uint32_t>(2), end = get_arg_val<uint32_t>(3);
    cb_reserve_back(1,1);
    noc_async_read(gamma.get_noc_addr(0),get_write_ptr(1),32);
    for (uint32_t col = begin; col < end; col += SUM_COLS) {
        cb_reserve_back(0,2);
        const uint32_t base = get_write_ptr(0);
#ifdef SUM_STRIPS
        static_assert(SUM_COLS == 4);
        noc_async_read(rows.get_noc_addr(col/2), base, 2048);
        noc_async_read(rows.get_noc_addr(col/2 + 1), base + 2048, 2048);
#else
        for (uint32_t e = 0; e < 8; ++e) {
            for (uint32_t c = 0; c < SUM_COLS; ++c) {
                const uint64_t src = rows.get_noc_addr(e*cols+col+c);
                const uint32_t dest = base + e*512 + c*128;
                // The unused second row of a 64-byte read is never written
                // to a result. Only rows 0 and 2 of each group escape.
                noc_async_read(src,dest,64);
                noc_async_read(src+512,dest+64,64);
            }
        }
#endif
        noc_async_read_barrier();
        if (col == begin) cb_push_back(1,1);
        cb_push_back(0,2);
    }
}
