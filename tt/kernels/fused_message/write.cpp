// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

#if SHARED_GATES
#include "../shared_panel.hpp"
#endif
void kernel_main() {
    constexpr auto oa = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(oa, get_common_arg_val<uint32_t>(0), 2048);
#if SHARED_GATES
    constexpr auto da = TensorAccessorArgs<oa.next_compile_time_args_offset()>();
    constexpr auto fa = TensorAccessorArgs<da.next_compile_time_args_offset()>();
    constexpr auto ma = TensorAccessorArgs<fa.next_compile_time_args_offset()>();
    const auto down = TensorAccessor(da,get_common_arg_val<uint32_t>(1),2048);
    const auto f = TensorAccessor(fa,get_common_arg_val<uint32_t>(2),2048);
    const auto m = TensorAccessor(ma,get_common_arg_val<uint32_t>(3),2048);
    const uint32_t col = 6*get_arg_val<uint32_t>(2);
    cb_reserve_back(12,24);
    for (uint32_t j=0; j<6; ++j) {
        for (uint32_t k=0; k<2; ++k) {
            const uint32_t page=k*72+col+j;
            const uint32_t dst=get_write_ptr(12)+(4*j+2*k)*2048;
            noc_async_read(f.get_noc_addr(page),dst,2048);
            noc_async_read(m.get_noc_addr(page),dst+2048,2048);
        }
    }
    shared_panel<288,2048>(down,2);
    cb_push_back(12,24);
#endif
    const uint32_t end = get_arg_val<uint32_t>(1)*72;
    for (uint32_t i=get_arg_val<uint32_t>(0)*72; i<end; i+=6) {
        cb_wait_front(2,6);
        for (uint32_t j=0; j<6; ++j)
            noc_async_write(get_read_ptr(2)+j*2048,out.get_noc_addr(i+j),2048);
        noc_async_write_barrier();
        cb_pop_front(2,6);
    }
}
