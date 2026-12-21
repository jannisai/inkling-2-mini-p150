// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto spec = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(spec, get_arg_val<uint32_t>(2), 2048);
    for (uint32_t job = get_arg_val<uint32_t>(0); job < get_arg_val<uint32_t>(1); ++job) {
        const uint32_t t = 4 * (job / 2) + (job & 1);
        cb_wait_front(2, 2);
        const uint32_t ptr = get_read_ptr(2);
        noc_async_write(ptr, out.get_noc_addr(t), 2048);
        noc_async_write(ptr + 2048, out.get_noc_addr(t + 2), 2048);
        noc_async_write_barrier();
        cb_pop_front(2, 2);
    }
}
