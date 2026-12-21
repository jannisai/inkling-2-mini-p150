// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main(){
    constexpr auto oa=TensorAccessorArgs<0>(); const auto out=TensorAccessor(oa,get_arg_val<uint32_t>(0),4096);
    const uint32_t col=get_arg_val<uint32_t>(3);
    for(uint32_t r=get_arg_val<uint32_t>(1);r<get_arg_val<uint32_t>(2);++r){
        cb_wait_front(2,2);const uint32_t buf=get_read_ptr(2);
        for(uint32_t j=0;j<2;++j)noc_async_write(buf+j*4096,out.get_noc_addr(r*4+col+j),4096);
        noc_async_write_barrier();cb_pop_front(2,2);
    }
}
