// SPDX-License-Identifier: MIT
// Give one worker consecutive 32-token tiles of one 128-channel head.
// X and the convolution checkpoint are in token order. Head-major output
// is written by the normal flat-head writer, with no intermediate DRAM.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr uint32_t cols = get_compile_time_arg_val(1);
    constexpr auto xp = TensorAccessorArgs<2>();
    constexpr auto wp = TensorAccessorArgs<xp.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xp, get_arg_val<uint32_t>(0), 4096);
    const auto w = TensorAccessor(wp, get_arg_val<uint32_t>(1), 4096);
    const uint32_t first = get_arg_val<uint32_t>(2), stop = get_arg_val<uint32_t>(3);
#ifdef INK_HEAD_HISTORY
    constexpr auto hp = TensorAccessorArgs<wp.next_compile_time_args_offset()>();
    const auto history = TensorAccessor(hp, get_arg_val<uint32_t>(4), 4096);
#endif
    constexpr uint32_t tile = 4096;
    const uint32_t scratch = get_write_ptr(2);
    const uint32_t pair = get_write_ptr(3);
    for (uint32_t job = first; job < stop; ++job) {
        const uint32_t head = job / rows;
        const uint32_t row = job % rows;
        const uint32_t col = 4 * head;
        const uint32_t source = INK_STENCIL_START + col;
        const uint32_t cur = pair + (row & 1) * 4 * tile;
        const uint32_t prev = pair + ((row + 1) & 1) * 4 * tile;
        const bool init = row == 0 || job == first;
        cb_reserve_back(0, 16);
        for (uint32_t t = 0; t < 4; ++t) {
            noc_async_read(x.get_noc_addr(row * cols + source + t), cur + tile * t, tile);
            if (!init) continue;
            noc_async_read(w.get_noc_addr(col + t), scratch + tile * t, tile);
            if (row != 0) {
                noc_async_read(x.get_noc_addr((row - 1) * cols + source + t), prev + tile * t, tile);
            } else {
                // Only the final three time rows of the previous tile are read.
                for (uint32_t f = 0; f < 2; ++f) {
                    for (uint32_t lag = 1; lag <= 3; ++lag) {
                        const uint32_t addr = prev + tile * t + (2 + f) * 1024 + (16 - lag) * 64;
#ifdef INK_HEAD_HISTORY
                        noc_async_read(history.get_noc_addr(col + t, f * 1024 + (lag - 1) * 64), addr, 64);
#else
                        noc_async_read<64>(get_noc_addr(MEM_ZEROS_BASE), addr, 64);
#endif
                    }
                }
            }
        }
        noc_async_read_barrier();
        // This CB spans one head. Re-publish its immutable expanded rows
        // for subsequent jobs, waiting for the consumer only after X arrives.
#ifndef HEADROWS_PIN
        cb_reserve_back(1, 16);
#endif
        if (init) {
#ifdef HEADROWS_PIN
            cb_reserve_back(1, 16);
#endif
            const uint32_t weights = get_write_ptr(1);
            noc_async_read_one_packet_set_state(get_noc_addr(scratch), 64);
            for (uint32_t t = 0; t < 4; ++t) {
                for (uint32_t lag = 0; lag < 4; ++lag) {
                    for (uint32_t f = 0; f < 4; ++f) {
                        const uint32_t src = scratch + t * tile + (f & 1) * 1024 + (3 - lag) * 64;
                        const uint32_t dst = weights + (t * 4 + lag) * tile + f * 1024;
#pragma GCC unroll 16
                        for (uint32_t r = 0; r < 16; ++r)
                            noc_async_read_one_packet_with_state(src, dst + 64 * r);
                    }
                }
            }
        }
        const uint32_t dst = get_write_ptr(0);
        for (uint32_t t = 0; t < 4; ++t) {
            const uint32_t result = dst + 4 * t * tile;
            const uint32_t source = cur + t * tile;
            noc_async_read(get_noc_addr(source), result, tile);
            for (uint32_t lag = 1; lag < 4; ++lag) {
                for (uint32_t f = 0; f < 4; ++f) {
                    const uint32_t previous = (f < 2 ? prev + t * tile : source) + (f ^ 2) * 1024;
                    const uint32_t face = result + tile * lag + f * 1024;
                    noc_async_read(get_noc_addr(previous + (16 - lag) * 64), face, 64 * lag);
                    noc_async_read(get_noc_addr(source + f * 1024), face + 64 * lag, 64 * (16 - lag));
                }
            }
        }
        noc_async_read_barrier();
#ifdef HEADROWS_PIN
        if (init) cb_push_back(1, 16);
#else
        cb_push_back(1, 16);
#endif
        cb_push_back(0, 16);
    }
}
