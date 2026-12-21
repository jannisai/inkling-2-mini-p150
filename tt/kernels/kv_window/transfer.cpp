// SPDX-License-Identifier: MIT
// The worker that owns a temporary L1 tile pulls its value directly.
// Run the two halves of a K/V pair on the two data movement processors.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr uint32_t near = get_compile_time_arg_val(1);
    constexpr uint32_t span = get_compile_time_arg_val(2);
    constexpr uint32_t first = get_compile_time_arg_val(3);
    constexpr uint32_t bytes = 2048;
    constexpr uint32_t sink = 128 / 8;
    constexpr uint32_t extent = sink + near + span;
    constexpr auto a = TensorAccessorArgs<4>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const uint32_t active = get_common_arg_val<uint32_t>(0);
    const uint32_t saved = get_common_arg_val<uint32_t>(1);
    const uint32_t zero = get_common_arg_val<uint32_t>(2);
    const uint32_t result = get_common_arg_val<uint32_t>(3);
    const auto x = TensorAccessor(a, active, bytes);
    const auto hist = TensorAccessor(a, saved, bytes);
    const auto dummy = TensorAccessor(a, zero, bytes);
    const auto target = TensorAccessor(b, result, bytes);
    const auto our_core = get_noc_addr(0u) >> 32;
    const auto history_addr = [&](uint32_t h, uint32_t tile) {
#ifdef INK_RING_SOURCE
        // Every 64-row page contains eight heads of eight BF16 tiles.
        // The 16 pages needed here can cross the physical ring end once.
        uint32_t page = get_common_arg_val<uint32_t>(4) + tile / 8;
        page = page < 17 ? page : page - 17;
        return hist.get_noc_addr((page * 8 + h) * 8 + tile % 8);
#else
        return hist.get_noc_addr(h * near + tile);
#endif
    };
    for (uint32_t bank = 0; bank < NUM_L1_BANKS; ++bank) {
        if (target.get_noc_addr(bank) >> 32 != our_core) continue;
        for (uint32_t p = bank; p < extent * 8; p += NUM_L1_BANKS) {
            const uint32_t h = p / extent, pos = p % extent;
            const uint32_t addr = static_cast<uint32_t>(target.get_noc_addr(p));
            const auto src = pos < sink ? dummy.get_noc_addr(h*sink + pos) :
                             pos < sink + near ? history_addr(h, pos - sink) :
                             x.get_noc_addr(h*rows + first + pos - sink - near);
            noc_async_read<bytes>(src, addr, bytes);
        }
    }
    noc_async_read_barrier();
}
