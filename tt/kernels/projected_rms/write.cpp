// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
#ifdef WRITER_PANEL
#include "../shared_panel.hpp"
#endif
void kernel_main() {
    constexpr auto p=TensorAccessorArgs<0>();
    const auto out=TensorAccessor(p,get_arg_val<uint32_t>(2),4096);
#ifdef WRITER_PANEL
    constexpr uint32_t next=p.next_compile_time_args_offset();
    constexpr uint32_t cols=get_compile_time_arg_val(next);
    constexpr auto wp=TensorAccessorArgs<next+1>();
    const auto w=TensorAccessor(wp,get_arg_val<uint32_t>(3),2048);
    shared_panel<4*cols,2048>(w,4);
#endif
    for(uint32_t tile=get_arg_val<uint32_t>(0);tile<get_arg_val<uint32_t>(1);++tile) {
        cb_wait_front(2,1); noc_async_write(get_read_ptr(2),out.get_noc_addr(tile),4096);
        noc_async_write_barrier(); cb_pop_front(2,1);
    }
}
