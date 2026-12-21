// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t tokens=get_compile_time_arg_val(0), width=get_compile_time_arg_val(1);
    constexpr auto xp=TensorAccessorArgs<2>();
    constexpr auto ip=TensorAccessorArgs<xp.next_compile_time_args_offset()>();
    const auto data=TensorAccessor(xp,get_arg_val<uint32_t>(0),width*2);
    const auto dest=TensorAccessor(ip,get_arg_val<uint32_t>(1),256);
    const uint32_t first=get_arg_val<uint32_t>(2),end=get_arg_val<uint32_t>(3);
    const uint32_t plan=get_write_ptr(3),zero=get_write_ptr(5);
    for(uint32_t i=0;i<tokens/8;++i) noc_async_read(dest.get_noc_addr(i),plan+i*256,256);
    auto* source=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(4));
    auto* zero_words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero);
    for(uint32_t i=0;i<(end-first)*32;++i) source[i]=tokens;
    for(uint32_t i=0;i<width/2;++i) zero_words[i]=0;
    noc_async_read_barrier(); invalidate_l1_cache();
    const auto* destination=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan);
    for(uint32_t i=0;i<tokens*8;++i) {
        const uint32_t row=destination[i]-first*32;
        if(row<(end-first)*32) source[row]=i/8;
    }
    for(uint32_t group=first;group<end;++group) {
        cb_reserve_back(0,width/32);
        const uint32_t output=get_write_ptr(0);
        for(uint32_t row=0;row<32;++row) {
            const uint32_t token=source[(group-first)*32+row];
            const uint64_t addr=token==tokens?get_noc_addr(zero):data.get_noc_addr(token);
            noc_async_read(addr,output+row*width*2,width*2);
        }
        noc_async_read_barrier(); cb_push_back(0,width/32);
    }
}
