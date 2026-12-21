// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

static inline void zero_region(uint64_t target, uint32_t size) {
    while (size > 0) {
        const uint32_t count = size < MEM_ZEROS_SIZE ? size : MEM_ZEROS_SIZE;
        noc_async_write(MEM_ZEROS_BASE, target, count);
        target += count;
        size -= count;
    }
}

#ifdef INK_SUM_COMMON
#include "../worker_range.hpp"
#endif

// Define WIDEN_ROW: a float32 output (see below). Without it a bf16 output.
void kernel_main() {
    constexpr auto args = TensorAccessorArgs<1>();
#ifdef WIDEN_ROW
    constexpr uint32_t page = 4096;
#else
    constexpr uint32_t page = 2048;
#endif
#ifdef INK_SUM_COMMON
    const auto out = TensorAccessor(args, get_common_arg_val<uint32_t>(3), page);
    const auto range = InkWorkerRange::current();
    const uint32_t begin = range.first, end = range.stop;
#else
    const auto out = TensorAccessor(args, get_arg_val<uint32_t>(0), page);
    const uint32_t begin = get_arg_val<uint32_t>(1);
    const uint32_t end = get_arg_val<uint32_t>(2);
#endif
#ifdef WIDEN_ROW
    // The output is float32: the rounded bf16 sums of row 0 written as their float32 values (exact), the rest of
    // the tile zero, as a typecast of the bf16 output would give. Scratch: one float32 tile page of buffer 3.
    const uint32_t scratch = get_write_ptr(3);
    for (uint32_t column = begin; column < end; ++column) {
        cb_wait_front(2, 1);
        const uint32_t src = get_read_ptr(2);
        const uint64_t dest = out.get_noc_addr(column);
        auto* narrow = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
        auto* wide = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
        for (uint32_t i = 0; i < 16; ++i) {
            wide[i] = static_cast<uint32_t>(narrow[i]) << 16;            // columns 0..15: face 0, row 0
            wide[16 + i] = static_cast<uint32_t>(narrow[32 + i]) << 16;  // columns 16..31: face 1, row 0
        }
        noc_async_write(scratch, dest, 64);
        zero_region(dest + 64, 960);
        noc_async_write(scratch + 64, dest + 1024, 64);
        zero_region(dest + 1088, 3008);
        noc_async_write_barrier();
        cb_pop_front(2, 1);
    }
#else
    for (uint32_t column = begin; column < end; ++column) {
        cb_wait_front(2, 1);
        const uint32_t src = get_read_ptr(2);
        const uint64_t dest = out.get_noc_addr(column);
        noc_async_write(src, dest, 32);
        zero_region(dest + 32, 480);
        noc_async_write(src + 64, dest + 512, 32);
        zero_region(dest + 544, 1504);
        noc_async_write_barrier();
        cb_pop_front(2, 1);
    }
#endif
}
