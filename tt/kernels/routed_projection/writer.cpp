// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t nt=get_compile_time_arg_val(0), strip=get_compile_time_arg_val(1);
    constexpr auto args=TensorAccessorArgs<2>();
    const uint32_t bytes=get_tile_size(2);
    const auto y=TensorAccessor(args,get_arg_val<uint32_t>(0),bytes);
    const uint32_t first=get_arg_val<uint32_t>(1), end=get_arg_val<uint32_t>(2), col=get_arg_val<uint32_t>(3);
    for (uint32_t g=first;g<end;++g) {
        cb_wait_front(2,strip);
        const uint32_t addr=get_read_ptr(2);
        for (uint32_t j=0;j<strip;++j)
            noc_async_write(addr+j*bytes,y.get_noc_addr(g*nt+col+j),bytes);
        noc_async_write_barrier();
        cb_pop_front(2,strip);
    }
}
