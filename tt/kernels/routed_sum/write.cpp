// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t width=get_compile_time_arg_val(0),tiles=(width+1023)/1024;
    constexpr auto param=TensorAccessorArgs<1>();
    const auto out=TensorAccessor(param,get_arg_val<uint32_t>(0),width*2);
    const uint32_t first=get_arg_val<uint32_t>(1),end=get_arg_val<uint32_t>(2);
    for(uint32_t i=first;i<end;++i) {
        cb_wait_front(2,tiles);
        noc_async_write(get_read_ptr(2),out.get_noc_addr(i),width*2);
        noc_async_write_barrier(); cb_pop_front(2,tiles);
    }
}
