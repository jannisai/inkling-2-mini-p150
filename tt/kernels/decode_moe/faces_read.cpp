// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

#ifdef INK_SUM_COMMON
#include "../worker_range.hpp"
#endif

void kernel_main() {
    constexpr uint32_t columns = get_compile_time_arg_val(0);
    constexpr auto row_args = TensorAccessorArgs<1>();
    constexpr auto gain_args = TensorAccessorArgs<row_args.next_compile_time_args_offset()>();
#ifdef INK_SUM_COMMON
    const auto rows = TensorAccessor(row_args, get_common_arg_val<uint32_t>(3), 2048);
    const auto gains = TensorAccessor(gain_args, get_common_arg_val<uint32_t>(4), 4096);
    const auto range = InkWorkerRange::current();
    const uint32_t begin = range.first, end = range.stop;
#else
    const auto rows = TensorAccessor(row_args, get_arg_val<uint32_t>(0), 2048);
    const auto gains = TensorAccessor(gain_args, get_arg_val<uint32_t>(1), 4096);
    const uint32_t begin = get_arg_val<uint32_t>(2);
    const uint32_t end = get_arg_val<uint32_t>(3);
#endif

    cb_reserve_back(1, 1);
    noc_async_read(gains.get_noc_addr(0), get_write_ptr(1), 32);
    noc_async_read_barrier();
    cb_push_back(1, 1);

    bool initialized = false;
    for (uint32_t column = begin; column < end; ++column) {
        cb_reserve_back(0, 2);
        const uint32_t pair = get_write_ptr(0);
        // This two-page CB always wraps to the same pair. Clear it once so
        // inactive SFPU lanes start from defined inputs on each launch.
        if (!initialized) {
            for (uint32_t offset = 0; offset < 4096; offset += MEM_ZEROS_SIZE) {
                const uint32_t left = 4096 - offset;
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), pair + offset,
                               left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
            }
            noc_async_read_barrier();
            initialized = true;
        }
        for (uint32_t expert = 0; expert < 8; ++expert) {
            // Two 16-element strips form one physical row in the source. Put
            // them in face rows 0 and 2 to preserve Blackhole DRAM read alignment.
            const uint32_t tile = expert * columns + column;
            const uint32_t face = pair + 512 * expert;
            noc_async_read(rows.get_noc_addr(tile), face, 32);
            noc_async_read(rows.get_noc_addr(tile, 512), face + 64, 32);
        }
        noc_async_read_barrier();
        cb_push_back(0, 2);
    }
}
