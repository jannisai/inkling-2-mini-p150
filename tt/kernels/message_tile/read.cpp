// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t strip = get_compile_time_arg_val(0), width = get_compile_time_arg_val(1);
    constexpr auto ga = TensorAccessorArgs<2>();
    constexpr auto fa = TensorAccessorArgs<ga.next_compile_time_args_offset()>();
    constexpr auto wa = TensorAccessorArgs<fa.next_compile_time_args_offset()>();
    constexpr auto ha = TensorAccessorArgs<wa.next_compile_time_args_offset()>();
    constexpr auto ma = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    const auto g = TensorAccessor(ga, get_common_arg_val<uint32_t>(0), 4096);
    const auto f = TensorAccessor(fa, get_common_arg_val<uint32_t>(1), 2048);
    const auto w = TensorAccessor(wa, get_common_arg_val<uint32_t>(2), 2048);
    const auto h = TensorAccessor(ha, get_common_arg_val<uint32_t>(3), 4096);
    const auto m = TensorAccessor(ma, get_common_arg_val<uint32_t>(4), 4096);
    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t lo = get_arg_val<uint32_t>(1), hi = get_arg_val<uint32_t>(2);
    cb_reserve_back(1, 4*strip);
    for (uint32_t j = 0; j < strip; ++j) {
        for (uint32_t k = 0; k < 2; ++k) {
            const uint32_t page = k*width + col + j;
            const uint32_t pos = get_write_ptr(1) + (4*j + 2*k)*2048;
            noc_async_read(f.get_noc_addr(page), pos, 2048);
            noc_async_read(w.get_noc_addr(page), pos+2048, 2048);
        }
    }
    for (uint32_t row = lo; row < hi; ++row) {
        cb_reserve_back(0, 2);
        cb_reserve_back(3, 2*strip);
        for (uint32_t k = 0; k < 2; ++k)
            noc_async_read(g.get_noc_addr(2*row+k), get_write_ptr(0) + k*4096, 4096);
        for (uint32_t j = 0; j < strip; ++j) {
            const uint32_t page = row*width + col + j;
            const uint32_t pos = get_write_ptr(3) + 8192*j;
            noc_async_read(h.get_noc_addr(page), pos, 4096);
            noc_async_read(m.get_noc_addr(page), pos+4096, 4096);
        }
        noc_async_read_barrier();
        if (row == lo) cb_push_back(1, 4*strip);
        cb_push_back(0, 2);
        cb_push_back(3, 2*strip);
    }
}
