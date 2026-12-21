// SPDX-License-Identifier: MIT
// The layout pads H to 32, so one token covers head_dim/32 consecutive full tiles.
#include "api/dataflow/dataflow_api.h"

#ifndef HEADROWS_OUTPUT_BYTES
#define HEADROWS_OUTPUT_BYTES 4096
#endif
void kernel_main() {
    constexpr uint32_t tiles = get_compile_time_arg_val(0);
    constexpr auto params = TensorAccessorArgs<1>();
    const auto tensor = TensorAccessor(params, get_arg_val<uint32_t>(0), HEADROWS_OUTPUT_BYTES);
    const uint32_t first = get_arg_val<uint32_t>(1), end = get_arg_val<uint32_t>(2);
    for (uint32_t token = first; token < end; ++token) {
#ifdef HEADROWS_WRITE
        cb_wait_front(6, tiles);
        const uint32_t address = get_read_ptr(6);
        for (uint32_t i = 0; i < tiles; ++i)
            noc_async_write(address + i * HEADROWS_OUTPUT_BYTES, tensor.get_noc_addr(token * tiles + i), HEADROWS_OUTPUT_BYTES);
        noc_async_write_barrier();
        cb_pop_front(6, tiles);
#else
        cb_reserve_back(0, tiles);
        const uint32_t address = get_write_ptr(0);
        for (uint32_t i = 0; i < tiles; ++i)
            noc_async_read(tensor.get_noc_addr(token * tiles + i), address + i * 4096, 4096);
        noc_async_read_barrier();
        cb_push_back(0, tiles);
#endif
    }
}
