// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t page=get_compile_time_arg_val(0);
    constexpr auto spec=TensorAccessorArgs<1>();
    const auto out=TensorAccessor(spec,get_arg_val<uint32_t>(0),page);
    for(uint32_t tile=get_arg_val<uint32_t>(1);tile<get_arg_val<uint32_t>(2);++tile) {
        cb_wait_front(2,1);
        noc_async_write(get_read_ptr(2),out.get_noc_addr(tile),page);
        noc_async_write_barrier(); cb_pop_front(2,1);
    }
}
