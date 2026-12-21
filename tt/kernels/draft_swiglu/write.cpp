// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto in = TensorAccessorArgs<0>();
    constexpr auto out = TensorAccessorArgs<in.next_compile_time_args_offset()>();
    const auto y=TensorAccessor(out,get_arg_val<uint32_t>(1),2048);
    const uint32_t start=get_arg_val<uint32_t>(2), finish=get_arg_val<uint32_t>(3);
    const uint32_t n=finish-start;
    cb_wait_front(2,n);
    const uint32_t src=get_read_ptr(2);
    for (uint32_t j=0; j<n; ++j)
        noc_async_write(src+2048*j,y.get_noc_addr(start+j),2048);
    noc_async_write_barrier();
    cb_pop_front(2,n);
}
