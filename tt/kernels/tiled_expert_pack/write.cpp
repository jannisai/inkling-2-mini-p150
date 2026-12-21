// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t cols=get_compile_time_arg_val(0);
    constexpr auto args=TensorAccessorArgs<1>();
    const auto out=TensorAccessor(args,get_arg_val<uint32_t>(0),2048);
    for(uint32_t group=get_arg_val<uint32_t>(1);group<get_arg_val<uint32_t>(2);++group) {
        cb_wait_front(2,cols);
        for(uint32_t j=0;j<cols;++j) noc_async_write(get_read_ptr(2)+2048*j,out.get_noc_addr(group*cols+j),2048);
        noc_async_write_barrier(); cb_pop_front(2,cols);
    }
}
