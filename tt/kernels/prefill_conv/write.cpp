// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t rows=get_compile_time_arg_val(0),cols=get_compile_time_arg_val(1);
    constexpr auto params=TensorAccessorArgs<2>();
    const auto out=TensorAccessor(params,get_arg_val<uint32_t>(0),4096);
    const uint32_t first=get_arg_val<uint32_t>(1),end=get_arg_val<uint32_t>(2);
    for(uint32_t job=first;job<end;++job) {
        cb_wait_front(2,1);
        noc_async_write(get_read_ptr(2),out.get_noc_addr((job%rows)*cols+job/rows),4096);
        noc_async_write_barrier(); cb_pop_front(2,1);
    }
}
