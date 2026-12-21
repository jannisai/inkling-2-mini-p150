// SPDX-License-Identifier: MIT
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reg_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "layout.hpp"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
// Keep the two roundings of the ordinary multiply followed by add.
// The SFPI compiler may otherwise turn the expression into one FMA.
sfpi_inline sfpi::vFloat product(sfpi::vFloat a, sfpi::vFloat b) {
    return __builtin_rvtt_sfpmad(
        a.get(), b.get(), sfpi::vFloat(0.f).get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
}

void convolve_span() {
    using sfpi::dst_reg;
    using sfpi::vFloat;
#ifdef INK_DYNAMIC_CONV
    constexpr float scale = __builtin_bit_cast(float, get_compile_time_arg_val(2));
#endif
    // Record d is the oldest lag in the window. Its last consumer
    // runs before we replace it with the corresponding result.
#pragma GCC unroll 16
    for (int d = 0; d < int(C * N); ++d) {
        const int c = d % C;
        const vFloat x = dst_reg[d + 3 * C];
#ifdef INK_DYNAMIC_CONV
        // Match the full-attention K/V reduction, oldest lag first.
        const int coeff = R + 8 * ((d / C) * H + c / 4) + (c % 2);
        const auto a = vFloat(dst_reg[T + 3 * C + c]) + vFloat(dst_reg[coeff + 6]);
        const auto b = vFloat(dst_reg[T + 2 * C + c]) + vFloat(dst_reg[coeff + 4]);
        vFloat acc = product(vFloat(dst_reg[d]), a);
        acc = acc + product(vFloat(dst_reg[d + C]), b);
        const auto g = vFloat(dst_reg[T + C + c]) + vFloat(dst_reg[coeff + 2]);
        acc = acc + product(vFloat(dst_reg[d + 2 * C]), g);
        const auto e = vFloat(dst_reg[T + c]) + vFloat(dst_reg[coeff]);
        acc = acc + product(x, e);
        dst_reg[d] = (acc + x) * scale;
#else
        // Static coefficients already include the scale and current-row
        // residual. The unfused path starts with the most recent lag.
        vFloat acc = product(vFloat(dst_reg[d + 2 * C]), vFloat(dst_reg[T + c]));
        acc = acc + product(vFloat(dst_reg[d + C]), vFloat(dst_reg[T + C + c]));
        acc = acc + product(vFloat(dst_reg[d]), vFloat(dst_reg[T + 2 * C + c]));
        acc = acc + product(x, vFloat(dst_reg[T + 3 * C + c]));
        dst_reg[d] = vFloat(dst_reg[R + d]) + acc;
#endif
    }
}
#endif

void kernel_main() {
    compute_kernel_hw_startup(0, 2);
    copy_init(0);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    cb_wait_front(0, PAGES);
    tile_regs_acquire();
    for (uint32_t i = 0; i < PAGES; ++i) copy_tile(0, i, i);
    MATH((_llk_math_eltwise_unary_sfpu_params_(convolve_span, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(2, 1);
    pack_tile(0, 2);
    cb_push_back(2, 1);
    tile_regs_release();
    cb_pop_front(0, PAGES);
}
