// SPDX-License-Identifier: MIT
#pragma once

// FP32, two face rows per 32-channel column. Each pair of SFPU loads
// reads the even and odd lanes of FOUR adjacent face rows. Use the same
// even stride for every operand including an incomplete final worker.
constexpr uint32_t C = get_compile_time_arg_val(0);
constexpr uint32_t N = get_compile_time_arg_val(1);
constexpr uint32_t T = (3 + N) * C;  // tap weights follow three lags and N inputs
constexpr uint32_t R = T + 4 * C;    // residuals, or the additions to each head's taps
#ifdef INK_DYNAMIC_CONV
constexpr uint32_t H = C < 4 ? 1 : C / 4;
constexpr uint32_t SLOTS = R + 8 * H * N;
static_assert(C == 2 || C == 4 || C == 8);
#else
constexpr uint32_t SLOTS = R + C * N;
static_assert(C <= 12);
#endif
constexpr uint32_t PAGES = (SLOTS + 31) / 32;
static_assert(C % 2 == 0 && C * N <= 16 && PAGES <= 4);
