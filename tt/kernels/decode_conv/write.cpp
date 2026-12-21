// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
#include "dispatch.hpp"

#ifdef CONV_ZERO_DMA
// A source burst must stay inside the worker's hardware zero region.
static inline void write_zeros(uint64_t destination, uint32_t bytes) {
    while (bytes != 0) {
        const uint32_t count = bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE;
        noc_async_write(MEM_ZEROS_BASE, destination, count);
        destination += count;
        bytes -= count;
    }
}
#endif

void kernel_main() {
    constexpr auto oa = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(oa, conv_address(0), 4096);
    const auto range = conv_range(1);
    const uint32_t begin = range.first, end = range.stop;
#ifdef INK_CONV_REQUESTS
    const uint32_t live_rows = conv_address(1);
#elif defined(INK_CONV_SHARED)
    const uint32_t live_rows = get_common_arg_val<uint32_t>(4);
#else
    const uint32_t live_rows = get_arg_val<uint32_t>(3);
#endif
    for (uint32_t column = begin; column < end; ++column) {
        cb_wait_front(2, 1);
        const uint32_t source = get_read_ptr(2);
#ifdef CONV_NORM_X
        const uint64_t compact = get_noc_addr(CONV_NORM_X,CONV_NORM_Y,get_write_ptr(16)+128*column);
        noc_async_write(source,compact,64);
        noc_async_write(source+1024,compact+64,64);
#endif
        // Only the first 16 floats in faces 0 and 1 are part of the logical row.
        // Clear all padding before exposing the result to subsequent tiled operations.
#ifdef CONV_ZERO_DMA
        const uint32_t live = 64 * live_rows;
        const uint64_t destination = out.get_noc_addr(column);
        noc_async_write(source, destination, live);
        write_zeros(destination + live, 1024 - live);
        noc_async_write(source + 1024, destination + 1024, live);
        write_zeros(destination + 1024 + live, 3072 - live);
#else
        auto* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(source);
        for (uint32_t i = 16 * live_rows; i < 256; ++i) tile[i] = 0;
        for (uint32_t i = 256 + 16 * live_rows; i < 1024; ++i) tile[i] = 0;
        noc_async_write(source, out.get_noc_addr(column), 4096);
#endif
        noc_async_write_barrier();
        cb_pop_front(2, 1);
    }
#ifdef CONV_NORM_X
    noc_semaphore_inc(get_noc_addr(CONV_NORM_X,CONV_NORM_Y,get_semaphore(0)),1);
    noc_async_atomic_barrier();
#endif
}
