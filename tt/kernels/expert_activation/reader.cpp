// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t ft=get_compile_time_arg_val(0);
    constexpr auto args=TensorAccessorArgs<1>();
    const auto src=TensorAccessor(args,get_arg_val<uint32_t>(0),2048);
    const uint32_t begin=get_arg_val<uint32_t>(1),end=get_arg_val<uint32_t>(2);
    for (uint32_t tile=begin;tile<end;++tile) {
        cb_reserve_back(0,2);
        uint32_t addr=get_write_ptr(0);
        uint32_t gate=(tile/ft)*2*ft+tile%ft;
        noc_async_read(src.get_noc_addr(gate),addr,2048);
        noc_async_read(src.get_noc_addr(gate+ft),addr+2048,2048);
        noc_async_read_barrier();
        cb_push_back(0,2);
    }
}
