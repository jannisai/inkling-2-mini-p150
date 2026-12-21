// SPDX-License-Identifier: MIT
// Only two face rows of each stripe contain a live result. Scatter these
// into the two upper faces of the ordinary one-row output.
#include "api/dataflow/dataflow_api.h"

namespace {
inline void clear(uint64_t dst, uint32_t bytes) {
    while (bytes) {
        const uint32_t n = bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE;
        noc_async_write(MEM_ZEROS_BASE, dst, n);
        bytes -= n;
        dst += n;
    }
}
}

void kernel_main() {
    constexpr auto layout = TensorAccessorArgs<1>();
#ifdef WIDEN_ROW
    constexpr uint32_t page = 4096;
    cb_reserve_back(3,1);
    const uint32_t temp = get_write_ptr(3);
#else
    constexpr uint32_t page = 2048;
#endif
    const auto output = TensorAccessor(layout,get_arg_val<uint32_t>(0),page);
    const auto begin = get_arg_val<uint32_t>(1), end = get_arg_val<uint32_t>(2);
    for (uint32_t col = begin; col < end; col += SUM_COLS) {
        cb_wait_front(2,1);
        const uint32_t base = get_read_ptr(2);
        for (uint32_t c = 0; c < SUM_COLS; ++c) {
            const uint64_t dst = output.get_noc_addr(col+c);
            const uint32_t src = base+c*128;
#ifdef WIDEN_ROW
            const auto* a = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
            auto* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(temp+c*128);
            for (uint32_t i = 0; i < 16; ++i) {
                b[i] = static_cast<uint32_t>(a[i]) << 16;
                b[i+16] = static_cast<uint32_t>(a[i+32]) << 16;
            }
            noc_async_write(temp+c*128,dst,64);
            noc_async_write(temp+c*128+64,dst+1024,64);
#ifndef KEEP_ZEROED
            clear(dst+64,960);
            clear(dst+1088,3008);
#endif
#else
            noc_async_write(src,dst,32);
            noc_async_write(src+64,dst+512,32);
#ifndef KEEP_ZEROED
            clear(dst+32,480);
            clear(dst+544,1504);
#endif
#endif
        }
        noc_async_write_barrier();
        cb_pop_front(2,1);
    }
#ifdef WIDEN_ROW
    cb_push_back(3,1);
#endif
}
