// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

// Define ROW_ONLY (INKLING_UNBIND_ROWS=1): write row 0 of every output tile (the message) and leave the other 31
// rows as the allocation left them. Without it they are written with zeros, 3.9 KB per tile, which is most of the
// program's time (89 us per call at 48 messages).

void kernel_main() {
    constexpr uint32_t columns = get_compile_time_arg_val(0);
    constexpr uint32_t rows = get_compile_time_arg_val(1);
    constexpr uint32_t stride = get_compile_time_arg_val(2);
    constexpr auto source_args = TensorAccessorArgs<3>();
    constexpr auto dest_args = TensorAccessorArgs<source_args.next_compile_time_args_offset()>();
    const auto source = TensorAccessor(source_args, get_arg_val<uint32_t>(1), 4096);
    const uint32_t tile = get_write_ptr(0);
    const uint32_t zero = tile + 4096;
    auto* scratch = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero);
#ifndef ROW_ONLY
    for (uint32_t i = 0; i < 1024; ++i) scratch[i] = 0;
#else
    (void)scratch;
#endif
    for (uint32_t task = get_arg_val<uint32_t>(0); task < columns * ((rows + 31) / 32); task += stride) {
        noc_async_read(source.get_noc_addr(task), tile, 4096);
        noc_async_read_barrier();
        const uint32_t first = 32 * (task / columns);
        for (uint32_t j = 0; j < 32 && first + j < rows; ++j) {
            const auto out = TensorAccessor(dest_args, get_arg_val<uint32_t>(2 + first + j), 4096);
            const uint64_t dest = out.get_noc_addr(task % columns);
            const uint32_t offset = (j / 16) * 2048 + (j % 16) * 64;
            noc_async_write(tile + offset, dest, 64);
#ifndef ROW_ONLY
            noc_async_write(zero + 64, dest + 64, 960);
#endif
            noc_async_write(tile + offset + 1024, dest + 1024, 64);
#ifndef ROW_ONLY
            noc_async_write(zero + 1088, dest + 1088, 3008);
#endif
        }
        noc_async_write_barrier();
    }
}
