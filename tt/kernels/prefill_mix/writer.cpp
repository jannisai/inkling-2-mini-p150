// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t nq = get_compile_time_arg_val(0);
    constexpr auto params = TensorAccessorArgs<1>();
    const uint32_t bytes = get_tile_size(2);
    const uint32_t first = get_arg_val<uint32_t>(0), end = get_arg_val<uint32_t>(1);
    for (uint32_t tile = first; tile < end; ++tile) {
        for (uint32_t q = 0; q < nq; ++q) {
            const auto output = TensorAccessor(params, get_arg_val<uint32_t>(2+q), bytes);
            cb_wait_front(2, 1);
            noc_async_write(get_read_ptr(2), output.get_noc_addr(tile), bytes);
            noc_async_write_barrier();
            cb_pop_front(2, 1);
        }
    }
}
