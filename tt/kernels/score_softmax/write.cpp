// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t keys=get_compile_time_arg_val(0), tiles=(keys+1024)/1024;
    constexpr auto args=TensorAccessorArgs<1>();
    const auto target=TensorAccessor(args,get_arg_val<uint32_t>(0),keys*4);
    const uint32_t first=get_arg_val<uint32_t>(1),end=get_arg_val<uint32_t>(2);
    for(uint32_t job=first;job<end;++job) {
        cb_wait_front(5,tiles);
        noc_async_write(get_read_ptr(5),target.get_noc_addr(job),keys*4);
        noc_async_write_barrier();
        cb_pop_front(5,tiles);
    }
}
