// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto fmt = TensorAccessorArgs<0>();
#ifdef TAPS_BF16
    constexpr uint32_t bytes = 2048;
#else
    constexpr uint32_t bytes = 4096;
#endif
    const uint32_t hi = get_arg_val<uint32_t>(1);
    for (uint32_t t=get_arg_val<uint32_t>(0); t<hi; ++t) {
        cb_reserve_back(0,4);
        for (uint32_t k=0; k<4; ++k) {
            const auto x = TensorAccessor(fmt, get_arg_val<uint32_t>(2+k),bytes);
            noc_async_read(x.get_noc_addr(t),get_write_ptr(0)+bytes*k,bytes);
        }
        noc_async_read_barrier();
        cb_push_back(0,4);
    }
}
