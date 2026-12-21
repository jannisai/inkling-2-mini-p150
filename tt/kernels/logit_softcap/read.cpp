// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t nt = get_compile_time_arg_val(0), blocks = get_compile_time_arg_val(1);
    constexpr auto args = TensorAccessorArgs<2>();
    const auto logits = TensorAccessor(args, get_arg_val<uint32_t>(0), 2048);
#ifdef DRAFT_CORRECTION
    constexpr auto ca = TensorAccessorArgs<args.next_compile_time_args_offset()>();
    constexpr auto ba = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const auto correction = TensorAccessor(ca, get_arg_val<uint32_t>(3),4096);
    const auto bias = TensorAccessor(ba, get_arg_val<uint32_t>(4),4096);
    const uint32_t first = get_arg_val<uint32_t>(5);
#else
    constexpr uint32_t first = 0;
#endif
    for (uint32_t job = get_arg_val<uint32_t>(1); job < get_arg_val<uint32_t>(2); ++job) {
        const uint32_t row = first + job / blocks, start = 16 * (job % blocks);
        cb_reserve_back(0, 1);
        const uint32_t dst = get_write_ptr(0);
#ifdef DRAFT_CORRECTION
        // BF16 transaction alignment dictates the live half of each pair.
        // Place the two FP32 rows directly in that half, in the same face order.
        cb_reserve_back(5,1);
        cb_reserve_back(6,1);
        const uint32_t slot = (row % 2)*64;
        const uint32_t dc = get_write_ptr(5) + slot, db = get_write_ptr(6) + slot;
        const uint32_t offset = (row-first)/16*2048 + (row-first)%16*64;
#endif
        const uint32_t row_pair = (row / 16) * 1024 + ((row % 16) / 2) * 64;
        for (uint32_t t = 0; t < 16 && start+t < nt; ++t) {
            // Fetch two adjacent source rows to meet Blackhole NoC alignment. The writer
            // selects the requested row's half of each pair after the elementwise SFPU.
            noc_async_read(logits.get_noc_addr(start+t, row_pair), dst+128*t, 64);
            noc_async_read(logits.get_noc_addr(start+t, 512+row_pair), dst+128*t+64, 64);
#ifdef DRAFT_CORRECTION
            noc_async_read(correction.get_noc_addr(start+t, offset), dc+256*t,64);
            noc_async_read(correction.get_noc_addr(start+t, 1024+offset), dc+256*t+128,64);
            noc_async_read(bias.get_noc_addr(start+t, 0), db+256*t,64);
            noc_async_read(bias.get_noc_addr(start+t, 1024), db+256*t+128,64);
#endif
        }
        noc_async_read_barrier();
#ifdef DRAFT_CORRECTION
        cb_push_back(5,1);
        cb_push_back(6,1);
#endif
        cb_push_back(0,1);
    }
}
