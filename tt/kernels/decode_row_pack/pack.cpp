// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr auto source_args = TensorAccessorArgs<1>();
    constexpr auto output_args = TensorAccessorArgs<source_args.next_compile_time_args_offset()>();
    const auto output = TensorAccessor(output_args, get_arg_val<uint32_t>(2), 4096);
    const uint32_t tile = get_write_ptr(0);
    auto* padding = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
    for (uint32_t i = 0; i < 1024; ++i) padding[i] = 0;
    for (uint32_t col = get_arg_val<uint32_t>(0); col < get_arg_val<uint32_t>(1); ++col) {
        for (uint32_t row = 0; row < rows; ++row) {
            const auto src = TensorAccessor(source_args, get_arg_val<uint32_t>(3 + row), 4096);
            const uint32_t dest = tile + (row / 16) * 2048 + (row % 16) * 64;
            noc_async_read(src.get_noc_addr(col), dest, 64);
            noc_async_read(src.get_noc_addr(col) + 1024, dest + 1024, 64);
        }
        noc_async_read_barrier();
        noc_async_write(tile, output.get_noc_addr(col), 4096);
        noc_async_write_barrier();
    }
}
