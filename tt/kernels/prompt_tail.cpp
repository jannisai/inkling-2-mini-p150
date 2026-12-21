// SPDX-License-Identifier: MIT
// Replace just the final 128 FP32 rows. No worker touches the 4096-row
// prefix. A scratch tile is private to one worker from read to write.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cols = get_compile_time_arg_val(0);
    constexpr uint32_t workers = get_compile_time_arg_val(1);
    constexpr uint32_t count = get_compile_time_arg_val(2);
    constexpr auto a = TensorAccessorArgs<3>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr uint32_t bytes = 4096;
    constexpr uint32_t offset = (4096 / 128) * count;
    auto src = TensorAccessor(a, get_common_arg_val<uint32_t>(0), bytes);
    auto dst = TensorAccessor(b, get_common_arg_val<uint32_t>(1), bytes);
    const uint32_t first = get_absolute_logical_y() * cols + get_absolute_logical_x();
    uint32_t ptr = get_write_ptr(0);
    for (uint32_t t = first; t < count; t += workers, ptr += bytes) {
        noc_async_read<bytes>(src.get_noc_addr(t), ptr, bytes);
    }
    noc_async_read_barrier();
    ptr = get_write_ptr(0);
    for (uint32_t t = first; t < count; t += workers, ptr += bytes) {
        noc_async_write<bytes>(ptr, dst.get_noc_addr(offset + t), bytes);
    }
    noc_async_write_barrier();
}
