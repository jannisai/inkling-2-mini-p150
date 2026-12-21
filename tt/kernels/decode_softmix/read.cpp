// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main(){
    constexpr uint32_t depth=get_compile_time_arg_val(0),cols=get_compile_time_arg_val(2);
    constexpr auto la=TensorAccessorArgs<3>();
    constexpr auto sa=TensorAccessorArgs<la.next_compile_time_args_offset()>();
    const auto logits=TensorAccessor(la,get_arg_val<uint32_t>(2),4096);
    const auto states=TensorAccessor(sa,get_arg_val<uint32_t>(3),4096);
    const uint32_t local=get_write_ptr(6);
    noc_async_read(logits.get_noc_addr(0),local,4096);
    noc_async_read_barrier(); invalidate_l1_cache();
    const auto* scores=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(local);
    for(uint32_t job=get_arg_val<uint32_t>(0);job<get_arg_val<uint32_t>(1);++job){
        cb_reserve_back(0,1); cb_reserve_back(1,1);
        const uint32_t q=job/cols;
        auto* dest=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(0));
        for(uint32_t i=0;i<1024;++i)dest[i]=0xf149f2cau;
        for(uint32_t k=0;k<depth;++k)
            dest[(k/16)*256+k%16]=scores[(k/16)*512+(k%16)*16+q];
        noc_async_read(states.get_noc_addr(job%cols),get_write_ptr(1),4096);
        noc_async_read_barrier();cb_push_back(0,1);cb_push_back(1,1);
    }
}
