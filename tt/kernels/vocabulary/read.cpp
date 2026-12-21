// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cols = get_compile_time_arg_val(1);
    constexpr uint32_t tiles = get_compile_time_arg_val(0) * cols;
    constexpr uint32_t block = get_compile_time_arg_val(2) * cols;
    constexpr uint32_t bytes = get_compile_time_arg_val(3);
    constexpr uint32_t bursts = tiles / block;
    constexpr uint32_t burst = block * bytes;
    static_assert((bytes == 1088 || bytes == 576) && tiles % block == 0 && bursts >= 2);
    constexpr auto access = TensorAccessorArgs<4>();
    const auto src = TensorAccessor(access, get_arg_val<uint32_t>(0), bytes);
    const uint64_t base = src.get_noc_addr(get_arg_val<uint32_t>(1));
    const uint32_t count = get_arg_val<uint32_t>(2) * bursts;
    const uint32_t start = get_write_ptr(1);

    // Keep at most two transactions in flight. One block is reserved for
    // the previous transaction until it has been published to the consumer.
    for (uint32_t j = 0; j < count; ++j) {
        cb_reserve_back(1, 2 * block);
        noc_async_read_set_trid(1 + (j & 1));
        noc_async_read(base + j * burst, start + (j % (2 * bursts)) * burst, burst);
        if (j != 0) {
            noc_async_read_barrier_with_trid(2 - (j & 1));
            cb_push_back(1, block);
        }
    }
    noc_async_read_barrier_with_trid(2 - (count & 1));
    cb_push_back(1, block);
    noc_async_read_set_trid(0);
}
