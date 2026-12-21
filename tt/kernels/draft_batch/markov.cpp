// SPDX-License-Identifier: MIT
// A single DSpark Markov input. The left eight tiles carry the state.
// The other eight gather one 256-wide BF16 word and put it in row zero.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t page = get_compile_time_arg_val(0);
    constexpr uint32_t vocabulary = get_compile_time_arg_val(1);
    static_assert(get_compile_time_arg_val(2) == 16);
    constexpr auto tiled = TensorAccessorArgs<3>();
    constexpr auto index = TensorAccessorArgs<tiled.next_compile_time_args_offset()>();
    constexpr auto dense = TensorAccessorArgs<index.next_compile_time_args_offset()>();
    const uint32_t i = get_arg_val<uint32_t>(0);
    const auto state = TensorAccessor(tiled, get_arg_val<uint32_t>(1), 2048);
    const auto ids = TensorAccessor(index, get_arg_val<uint32_t>(2), page);
    const auto words = TensorAccessor(dense, get_arg_val<uint32_t>(3), 512);
    const auto out = TensorAccessor(tiled, get_arg_val<uint32_t>(4), 2048);
    const uint32_t pos = get_arg_val<uint32_t>(5);
    const uint32_t tmp = get_write_ptr(0);
    if (i < 8) {
        noc_async_read(state.get_noc_addr(i), tmp, 2048);
        noc_async_read_barrier();
    } else {
        noc_async_read(ids.get_noc_addr(pos), tmp+2048, 64);
        static_assert(MEM_ZEROS_SIZE >= 512);
        for (uint32_t face=0; face<4; ++face)
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), tmp+512*face, 512);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t token = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tmp+2048)[0];
        ASSERT(token < vocabulary);
        if (token < vocabulary) {
            noc_async_read(words.get_noc_addr(token, (i-8)*64), tmp+2048, 64);
            noc_async_read_barrier();
            noc_async_read(get_noc_addr(tmp+2048), tmp, 32);
            noc_async_read(get_noc_addr(tmp+2080), tmp+512, 32);
            noc_async_read_barrier();
        }
    }
    noc_async_write(tmp, out.get_noc_addr(i), 2048);
    noc_async_write_barrier();
}
