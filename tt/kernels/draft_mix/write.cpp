// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto fmt = TensorAccessorArgs<0>();
    const uint32_t hi = get_arg_val<uint32_t>(1);
    for (uint32_t t=get_arg_val<uint32_t>(0); t<hi; ++t) {
        cb_wait_front(2,4);
        for (uint32_t k=0; k<4; ++k) {
            const auto x = TensorAccessor(fmt, get_arg_val<uint32_t>(2+k),4096);
            noc_async_write(get_read_ptr(2)+4096*k,x.get_noc_addr(t),4096);
        }
        noc_async_write_barrier();
        cb_pop_front(2,4);
    }
}
