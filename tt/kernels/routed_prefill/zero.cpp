// SPDX-License-Identifier: MIT
// Initialize an interleaved BF16 row buffer locally, including all unused expert lanes.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t row_bytes = get_compile_time_arg_val(0);
    constexpr auto route_layout = TensorAccessorArgs<1>();
    constexpr auto layout = TensorAccessorArgs<route_layout.next_compile_time_args_offset()>();
    const auto output = TensorAccessor(layout, get_arg_val<uint32_t>(1), row_bytes);
    const uint32_t begin = get_arg_val<uint32_t>(2), end = get_arg_val<uint32_t>(3);
    const uint32_t addr = get_write_ptr(0);
    auto* zeros = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < row_bytes/4; ++i) zeros[i] = 0;
    for (uint32_t row = begin; row < end; ++row)
        noc_async_write(addr,output.get_noc_addr(row),row_bytes);
    noc_async_write_barrier();
}
