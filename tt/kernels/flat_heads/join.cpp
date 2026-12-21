// SPDX-License-Identifier: MIT
// Copy complete FP32 tiles. Input order is [head, row block, column tile].
// Output order is [row block, head, column tile]. Nothing goes through Dest.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr uint32_t heads = get_compile_time_arg_val(1);
    constexpr uint32_t cols = get_compile_time_arg_val(2);
    constexpr auto source_spec = TensorAccessorArgs<3>();
    constexpr auto dest_spec = TensorAccessorArgs<source_spec.next_compile_time_args_offset()>();
    const auto source = TensorAccessor(source_spec, get_arg_val<uint32_t>(0), 4096);
    const auto dest = TensorAccessor(dest_spec, get_arg_val<uint32_t>(1), 4096);
    const uint32_t first = get_arg_val<uint32_t>(2), stop = get_arg_val<uint32_t>(3);
    const uint32_t scratch = get_write_ptr(0);
    for (uint32_t job = first; job < stop; ++job) {
        const uint32_t head = job % heads;
        const uint32_t row = job / heads;
        for (uint32_t i = 0; i < cols; ++i) {
            const uint32_t tile = (head * rows + row) * cols + i;
            noc_async_read(source.get_noc_addr(tile), scratch + 4096 * i, 4096);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < cols; ++i) {
            noc_async_write(scratch + 4096 * i, dest.get_noc_addr(job * cols + i), 4096);
        }
        noc_async_write_barrier();
    }
}
