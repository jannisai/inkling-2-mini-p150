// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t strip = get_compile_time_arg_val(0), width = get_compile_time_arg_val(1);
    constexpr auto oa = TensorAccessorArgs<2>();
    const auto out = TensorAccessor(oa, get_common_arg_val<uint32_t>(0), 4096);
    const uint32_t col = get_arg_val<uint32_t>(0);
    for (uint32_t row = get_arg_val<uint32_t>(1); row < get_arg_val<uint32_t>(2); ++row) {
        cb_wait_front(2, strip);
        for (uint32_t j = 0; j < strip; ++j)
            noc_async_write(get_read_ptr(2) + j*4096, out.get_noc_addr(row*width + col + j), 4096);
        noc_async_write_barrier();
        cb_pop_front(2, strip);
    }
}
