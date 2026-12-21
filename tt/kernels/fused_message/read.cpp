// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

template <uint32_t cb, typename T>
inline void input_panel(const T& t, uint32_t row) {
    const uint32_t bytes=get_tile_size(cb);
    for (uint32_t i=0; i<72; i+=6) {
        cb_reserve_back(cb, 6);
        for (uint32_t j=0; j<6; ++j)
            noc_async_read(t.get_noc_addr(row*72+i+j), get_write_ptr(cb)+bytes*j, bytes);
        noc_async_read_barrier();
        cb_push_back(cb, 6);
    }
}

void kernel_main() {
    constexpr auto ha = TensorAccessorArgs<0>();
    constexpr auto ma = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    constexpr auto da = TensorAccessorArgs<ma.next_compile_time_args_offset()>();
    constexpr auto fa = TensorAccessorArgs<da.next_compile_time_args_offset()>();
    constexpr auto wa = TensorAccessorArgs<fa.next_compile_time_args_offset()>();
    constexpr auto sa = TensorAccessorArgs<wa.next_compile_time_args_offset()>();
    const auto h = TensorAccessor(ha, get_common_arg_val<uint32_t>(0), 4096);
    const auto m = TensorAccessor(ma, get_common_arg_val<uint32_t>(1), get_tile_size(6));
#if !SHARED_GATES
    const auto down = TensorAccessor(da, get_common_arg_val<uint32_t>(2), 2048);
    const auto f = TensorAccessor(fa, get_common_arg_val<uint32_t>(3), 2048);
    const auto w = TensorAccessor(wa, get_common_arg_val<uint32_t>(4), 2048);
#endif
    const auto scale = TensorAccessor(sa, get_common_arg_val<uint32_t>(5), 4096);
    cb_reserve_back(9, 12);
#if !SHARED_GATES
    cb_reserve_back(1, 288);
#endif
    for (uint32_t j=0; j<12; ++j)
        noc_async_read(scale.get_noc_addr(j), get_write_ptr(9)+4096*j, 4096);
#if !SHARED_GATES
    for (uint32_t j=0; j<288; ++j)
        noc_async_read(down.get_noc_addr(j), get_write_ptr(1)+2048*j, 2048);
#endif
    noc_async_read_barrier();
    cb_push_back(9, 12);
#if !SHARED_GATES
    cb_push_back(1, 288);
#endif
    const uint32_t end = get_arg_val<uint32_t>(1);
    for (uint32_t row=get_arg_val<uint32_t>(0); row<end; ++row) {
        input_panel<0>(h,row);
        input_panel<6>(m,row);
#if SHARED_GATES
        // All senders finish staging CB12 before publishing CB1. CB12
        // itself is published locally after that exchange.
        cb_wait_front(12,24);
#endif
        for (uint32_t col=0; col<72; col+=6) {
            cb_reserve_back(8,24);
            const uint32_t dst=get_write_ptr(8);
#if SHARED_GATES
            const uint32_t slot = SHARED_GATES == 2 ? (col/6 + get_arg_val<uint32_t>(2))%12 : col/6;
            const uint32_t xy = get_arg_val<uint32_t>(4+slot);
            noc_async_read(get_noc_addr(xy&65535, xy>>16, get_read_ptr(12)), dst, 24*2048);
#else
            for (uint32_t j=0; j<6; ++j) {
                for (uint32_t k=0; k<2; ++k) {
                    const uint32_t page=k*72+col+j;
                    const uint32_t addr=dst+(4*j+2*k)*2048;
                    noc_async_read(f.get_noc_addr(page),addr,2048);
                    noc_async_read(w.get_noc_addr(page),addr+2048,2048);
                }
            }
#endif
            noc_async_read_barrier();
            cb_push_back(8,24);
        }
    }
}
