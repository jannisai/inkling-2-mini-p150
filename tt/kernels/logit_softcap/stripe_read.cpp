// SPDX-License-Identifier: MIT
// One contiguous section of the physical vocabulary tiles per worker.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto format = TensorAccessorArgs<0>();
    const auto src = TensorAccessor(format, get_arg_val<uint32_t>(0), 2048);
    const uint32_t end = get_arg_val<uint32_t>(2);
    for (uint32_t i = get_arg_val<uint32_t>(1); i < end;) {
        const uint32_t n = end - i >= 4 ? 4 : end - i;
        cb_reserve_back(0, n);
        const uint32_t dest = get_write_ptr(0);
        for (uint32_t k = 0; k < n; ++k)
            noc_async_read(src.get_noc_addr(i+k), dest + k*2048, 2048);
        noc_async_read_barrier();
        cb_push_back(0, n);
        i += n;
    }
}
