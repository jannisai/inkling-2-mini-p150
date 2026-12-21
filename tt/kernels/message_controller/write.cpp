// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto p=TensorAccessorArgs<0>();
    const auto out=TensorAccessor(p,get_arg_val<uint32_t>(2),4096);
    for(uint32_t tile=get_arg_val<uint32_t>(0);tile<get_arg_val<uint32_t>(1);++tile) {
        cb_wait_front(2,1); noc_async_write(get_read_ptr(2),out.get_noc_addr(tile),4096);
        noc_async_write_barrier(); cb_pop_front(2,1);
    }
}
