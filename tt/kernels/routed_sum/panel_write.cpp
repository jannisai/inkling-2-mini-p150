// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto args=TensorAccessorArgs<0>();
    const auto out=TensorAccessor(args,get_arg_val<uint32_t>(0),2048);
    const uint32_t begin=get_arg_val<uint32_t>(1),end=get_arg_val<uint32_t>(2);
    for(uint32_t job=begin;job<end;++job) {
        cb_wait_front(2,32);
        for(uint32_t c=0;c<24;++c)
            noc_async_write(get_read_ptr(2)+2048*c,out.get_noc_addr(job*24+c),2048);
        noc_async_write_barrier();
        cb_pop_front(2,32);
    }
}
