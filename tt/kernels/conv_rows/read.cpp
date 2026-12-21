// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
#include "../decode_conv/dispatch.hpp"
#include "../projection_row.hpp"
#include "layout.hpp"

// Each (history, column) has a single owner, including all consecutive
// proposals of that sequence. Read displaced inputs before any updates.
// CB 0 holds the operands in chronological order. CB 1 is private scratch.
void kernel_main() {
    constexpr auto args = TensorAccessorArgs<2>();
    const auto hist = TensorAccessor(args, conv_address(0));
#ifdef INK_DYNAMIC_CONV
    constexpr auto xa = TensorAccessorArgs<args.next_compile_time_args_offset()>();
    constexpr auto da = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    const auto prev = TensorAccessor(args, conv_address(1));
#else
    const auto now = TensorAccessor(args, conv_address(1));
    const auto prev = TensorAccessor(args, conv_address(2));
#endif
    const auto range = conv_request_range();
    cb_reserve_back(0, PAGES);
    cb_reserve_back(1, 3);
    const uint32_t data = get_write_ptr(0), keep = get_write_ptr(1);
    for (uint32_t col = range.first; col < range.stop; ++col) {
        const uint32_t j = col - range.first;
        const auto h = hist.get_noc_addr(col);
        const auto p = prev.get_noc_addr(col);
        for (uint32_t f = 0; f < 2; ++f) {
            const uint32_t dst = data + j * 128 + f * 64;
            for (uint32_t t = 0; t < 3; ++t) {
                noc_async_read(h + f * 1024 + t * 64, dst + (2 - t) * C * 128, 64);
                noc_async_read(p + f * 1024 + t * 64, dst + (T + t * C) * 128, 64);
            }
#ifdef INK_DYNAMIC_CONV
            const auto fourth = p + f * 1024 + 192;
#else
            const auto fourth = now.get_noc_addr(col, f * 1024);
#endif
            noc_async_read(fourth, dst + (T + 3 * C) * 128, 64);
            if constexpr (N < 8) {
                noc_async_read(h + f * 1024, keep + j * 1024 + f * 512, (8 - N) * 64);
            }
        }
        for (uint32_t r = 0; r < N; ++r) {
#ifdef INK_DYNAMIC_CONV
            const auto src = TensorAccessor(xa, conv_address(2 + 2 * r)).get_noc_addr(col);
            constexpr auto face = projection_face_bytes(xa);
            if (j % 4 == 0) {
                const auto a = TensorAccessor(da, conv_address(3 + 2 * r));
                const auto bias = a.get_noc_addr(0, 1024 * (col / 16));
                noc_async_read(bias, keep + 8192 + 64 * (r * H + j / 4), 64);
            }
#else
            const auto src = TensorAccessor(args, conv_address(3 + r)).get_noc_addr(col);
            const auto skip = TensorAccessor(args, conv_address(3 + N + r)).get_noc_addr(col);
            constexpr uint32_t face = 1024;
#endif
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t dst = data + j * 128 + f * 64;
                noc_async_read(src + f * face, dst + (3 + r) * C * 128, 64);
#ifndef INK_DYNAMIC_CONV
                noc_async_read(skip + f * 1024, dst + (R + r * C) * 128, 64);
#endif
            }
        }
    }
    noc_async_read_barrier();
#ifdef INK_DYNAMIC_CONV
    invalidate_l1_cache();
    // The four coefficients of one head apply to all 128 channels.
    // Broadcast twice per scalar so both even and odd SFPU lanes see it.
    for (uint32_t k = 0; k < H * N; ++k) {
        const uint32_t local = (range.first / 4 + k % H) % 4;
        const auto* bias = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(keep + 8192 + 64 * k + 16 * local);
        for (uint32_t t = 0; t < 4; ++t) {
            const uint32_t scalar = bias[t];
            auto* vector = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(data + 128 * (R + 8 * k + 2 * t));
#pragma GCC unroll 64
            for (int i = 0; i < 64; ++i) vector[i] = scalar;
        }
    }
#endif
    cb_push_back(0, PAGES);
    // CB 0 is never reused. The math processor can consume the same
    // inputs while we update the three live lags and five rollback rows.
    for (uint32_t col = range.first; col < range.stop; ++col) {
        const uint32_t j = col - range.first;
        const auto h = hist.get_noc_addr(col);
        for (uint32_t f = 0; f < 2; ++f) {
            for (uint32_t r = 0; r < N; ++r) {
                const uint32_t v = (3 + N - 1 - r) * C + j;
                noc_async_write(data + v * 128 + f * 64, h + f * 1024 + r * 64, 64);
            }
            if constexpr (N < 8) {
                noc_async_write(keep + j * 1024 + f * 512, h + f * 1024 + N * 64, (8 - N) * 64);
            }
        }
    }
    noc_async_write_barrier();
}
