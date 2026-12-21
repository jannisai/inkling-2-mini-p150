// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto buffer = TensorAccessor(args, get_arg_val<uint32_t>(0), 4096);
    const uint32_t parts = get_arg_val<uint32_t>(1);
    cb_reserve_back(0,1);
    const uint32_t scratch = get_write_ptr(0);
    for (uint32_t i=0; i<parts; ++i) {
        const uint32_t arg = 2+4*i;
        const auto state = TensorAccessor(args,get_arg_val<uint32_t>(arg),4096);
        const uint32_t start = get_arg_val<uint32_t>(arg+1), offset = get_arg_val<uint32_t>(arg+2);
        const uint32_t length = get_arg_val<uint32_t>(arg+3);
        for (uint32_t j=0; j<length; ++j) {
            const auto state_addr = state.get_noc_addr(start+j), image_addr = buffer.get_noc_addr(offset+j);
#ifdef RESTORE
            noc_async_read(image_addr,scratch,4096);
            noc_async_read_barrier();
            noc_async_write(scratch,state_addr,4096);
#else
            noc_async_read(state_addr,scratch,4096);
            noc_async_read_barrier();
            noc_async_write(scratch,image_addr,4096);
#endif
            noc_async_write_barrier();
        }
    }
    cb_push_back(0,1);
}
