// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t weight_bytes = get_compile_time_arg_val(0);
    constexpr auto xa = TensorAccessorArgs<1>();
    constexpr auto wa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    const auto w = TensorAccessor(wa, get_arg_val<uint32_t>(2), weight_bytes);
    const uint32_t column = get_arg_val<uint32_t>(3);
    const uint32_t first = 8 * get_arg_val<uint32_t>(4);
    cb_reserve_back(0,8);
    cb_reserve_back(1,8);
    for (uint32_t j=0; j<8; ++j) {
        const uint32_t k = first+j;
        const auto input = TensorAccessor(xa,get_arg_val<uint32_t>(k>=72 ? 1 : 0),4096);
        const uint32_t dst = get_write_ptr(0)+4096*j;
        noc_async_read(input.get_noc_addr(k%72,0),dst,64);
        noc_async_read(input.get_noc_addr(k%72,1024),dst+1024,64);
#ifdef REQUEST_ROWS
        for (uint32_t r=1; r<REQUEST_ROWS; ++r) {
            const uint32_t which = 5 + 2*(r-1) + (k>=72);
            const auto row = TensorAccessor(xa,get_arg_val<uint32_t>(which),4096);
            noc_async_read(row.get_noc_addr(k%72),dst+r*64,64);
            noc_async_read(row.get_noc_addr(k%72,1024),dst+1024+r*64,64);
        }
#endif
        noc_async_read(w.get_noc_addr(2*k+column),get_write_ptr(1)+weight_bytes*j,weight_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(0,8);
    cb_push_back(1,8);
}
