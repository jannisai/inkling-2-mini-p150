// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t workers=get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto partial=TensorAccessor(a,get_arg_val<uint32_t>(0),256);
    const auto result=TensorAccessor(b,get_arg_val<uint32_t>(1),64);
    const uint32_t row=get_arg_val<uint32_t>(2);
    cb_reserve_back(0,1);
    uint32_t dst=get_write_ptr(0);
    for(uint32_t w=0; w<workers; ++w) noc_async_read(partial.get_noc_addr(w), dst+w*256,256);
    noc_async_read_barrier();
    invalidate_l1_cache();
    auto* ptr=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    uint32_t high=0,token=0xffffffff;
    for(uint32_t w=0; w<workers; ++w) {
        uint32_t val=ptr[64*w+2*row],at=ptr[64*w+2*row+1];
        if (val>high || (val==high && at<token)) { high=val; token=at; }
    }
    ptr[0]=token;
    for(uint32_t j=1; j<16; ++j) ptr[j]=0;
    noc_async_write(dst,result.get_noc_addr(row),64);
    noc_async_write_barrier();
}
