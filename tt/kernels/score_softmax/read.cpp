// SPDX-License-Identifier: MIT
// One job spans one head and query. Keep the sink in the reduction as an extra key.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t hcount=get_compile_time_arg_val(0), queries=get_compile_time_arg_val(1);
    constexpr uint32_t keys=get_compile_time_arg_val(2), extent=get_compile_time_arg_val(3);
    constexpr uint32_t window=get_compile_time_arg_val(4), tiles=(keys+1024)/1024;
    constexpr auto sa=TensorAccessorArgs<5>();
    constexpr auto ra=TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    constexpr auto ka=TensorAccessorArgs<ra.next_compile_time_args_offset()>();
    const auto scores=TensorAccessor(sa,get_arg_val<uint32_t>(0),keys*4);
    const auto relative=TensorAccessor(ra,get_arg_val<uint32_t>(1),extent*4);
    const auto sinks=TensorAccessor(ka,get_arg_val<uint32_t>(2),hcount*4);
    const uint32_t first=get_arg_val<uint32_t>(3), end=get_arg_val<uint32_t>(4), offset=get_arg_val<uint32_t>(5);
    const uint32_t raddr=get_write_ptr(6), saddr=get_write_ptr(7);
    const auto* table=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raddr);
    const auto* sink=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(saddr);
    for (uint32_t job=first;job<end;++job) {
        const uint32_t h=job/queries,q=job%queries,last=offset+q;
        cb_reserve_back(0,tiles);
        cb_reserve_back(1,tiles);
        uint32_t raw=get_write_ptr(0);
        auto* logits=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw);
        auto* bias=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(1));
        noc_async_read(scores.get_noc_addr(job), raw, keys*4);
        noc_async_read(relative.get_noc_addr(q*hcount+h),raddr,extent*4);
        noc_async_read(sinks.get_noc_addr(q),saddr,hcount*4);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t valid_start=window && last+1>window ? last+1-window : 0;
        const uint32_t rel_start=last+1>extent ? last+1-extent : 0;
        for (uint32_t k=0;k<valid_start;++k) bias[k]=0xff7fffffu;
        for (uint32_t k=valid_start;k<rel_start;++k) bias[k]=0;
        for (uint32_t k=valid_start>rel_start?valid_start:rel_start;k<=last;++k)
            bias[k]=table[last-k]&0xffffe000u;
        for (uint32_t k=last+1;k<keys;++k) bias[k]=0xff7fffffu;
        logits[keys]=sink[h]; bias[keys]=0;
        for(uint32_t k=keys+1;k<tiles*1024;++k) {logits[k]=0xff7fffffu; bias[k]=0;}
        cb_push_back(0,tiles);
        cb_push_back(1,tiles);
    }
}
