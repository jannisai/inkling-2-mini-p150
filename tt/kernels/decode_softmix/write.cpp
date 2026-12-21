// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main(){
    constexpr uint32_t cols=get_compile_time_arg_val(0);
    constexpr auto oa=TensorAccessorArgs<1>();
    for(uint32_t job=get_arg_val<uint32_t>(0);job<get_arg_val<uint32_t>(1);++job){
        const auto out=TensorAccessor(oa,get_arg_val<uint32_t>(2+job/cols),4096);
        cb_wait_front(2,1);noc_async_write(get_read_ptr(2),out.get_noc_addr(job%cols),4096);
        noc_async_write_barrier();cb_pop_front(2,1);
    }
}
