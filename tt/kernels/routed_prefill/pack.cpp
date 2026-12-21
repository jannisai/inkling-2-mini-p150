// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t row_bytes = get_compile_time_arg_val(0);
    constexpr uint32_t slots = get_compile_time_arg_val(1);
    constexpr uint32_t plan_rows = 8;
    constexpr uint32_t plan_bytes = plan_rows * slots * sizeof(uint32_t);
    constexpr auto x_args = TensorAccessorArgs<2>();
    constexpr auto plan_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto y_args = TensorAccessorArgs<plan_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), row_bytes);
    const auto plan = TensorAccessor(plan_args, get_arg_val<uint32_t>(1), plan_bytes);
    const auto y = TensorAccessor(y_args, get_arg_val<uint32_t>(2), row_bytes);
    uint32_t token = get_arg_val<uint32_t>(3);
    const uint32_t end = get_arg_val<uint32_t>(4);
    const uint32_t rows_l1 = get_write_ptr(0);
    const uint32_t plan_l1 = get_write_ptr(1);
    const auto destinations = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan_l1);

    while (token < end) {
        const uint32_t first = token % plan_rows;
        const uint32_t available = plan_rows - first;
        const uint32_t count = end - token < available ? end - token : available;
        noc_async_read<plan_bytes>(plan.get_noc_addr(token / plan_rows), plan_l1, plan_bytes);
        for (uint32_t j = 0; j < count; ++j) {
            noc_async_read(x.get_noc_addr(token + j), rows_l1 + j * row_bytes, row_bytes);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t j = 0; j < count; ++j) {
            for (uint32_t slot = 0; slot < slots; ++slot) {
                const uint32_t row = destinations[(first + j) * slots + slot];
                noc_async_write(rows_l1 + j * row_bytes, y.get_noc_addr(row), row_bytes);
            }
        }
        noc_async_write_barrier();
        token += count;
    }
}
