// SPDX-License-Identifier: MIT
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#if INK_COL_TAPS
#include "api/compute/sfpu_binary_bcast.h"
#endif
#include "api/compute/tile_move_copy.h"
#if INK_NARROW_STATIC
#include "api/compute/reconfig_data_format.h"
#endif
#ifdef INK_CONV_SHARED
#include "../worker_range.hpp"
#endif
#if INK_CONV_FOLD && defined(TRISC_MATH)
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
namespace {
using sfpi::vFloat;
using sfpi::dst_reg;

sfpi_inline vFloat term(vFloat x, vFloat weight) {
    // Match the FP32 multiply and separate addition of the old kernel.
    return __builtin_rvtt_sfpmad(x.get(),weight.get(),vFloat(0.f).get(),sfpi::SFPMAD_MOD1_OFFSET_NONE);
}

inline void stencil_sum() {
    constexpr float gain = __builtin_bit_cast(float, get_compile_time_arg_val(0));
    const vFloat scale(gain);
#pragma GCC unroll 4
    for (int q = 0; q < 4; ++q) {
        const int pos = q/2*8 + q%2;
        const vFloat a = dst_reg[128+pos];
        const vFloat b = dst_reg[130+pos];
        const vFloat c = dst_reg[132+pos];
        const vFloat d = dst_reg[134+pos];
#pragma GCC unroll 8
        for (int g = 0; g < 8; ++g) {
            const int i = (g/4)*16 + (g%4)*2 + pos;
            const vFloat x = dst_reg[i];
            vFloat y = term(x,a) + term(dst_reg[32+i],b);
            y = y + term(dst_reg[64+i],c);
            y = y + term(dst_reg[96+i],d);
            dst_reg[i] = vFloat(dst_reg[160+i]) + term(y+x,scale);
        }
    }
}
}
#endif
void kernel_main() {
    [[maybe_unused]] constexpr uint32_t scale=get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0,2); copy_init(0);
#ifdef INK_CONV_SHARED
    const auto range = InkWorkerRange::current();
    const uint32_t jobs = range.stop - range.first;
#else
    const uint32_t jobs=get_arg_val<uint32_t>(0);
#endif
#if INK_CONV_FOLD
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused,DST_ACCUM_MODE>()));
#endif
    for(uint32_t i=0;i<jobs;++i) {
        cb_wait_front(0,4); cb_wait_front(1,4);
#ifdef DYNAMIC_TAPS
        cb_wait_front(5,4);
#endif
        tile_regs_acquire();
#if INK_CONV_FOLD
        cb_wait_front(7,1);
#if INK_NARROW_STATIC
        reconfig_data_format_srca(0); copy_init(0);
#endif
        for (uint32_t k=0;k<4;++k) copy_tile(0,k,k);
#if INK_NARROW_STATIC
        reconfig_data_format_srca(1); copy_init(1);
#endif
        copy_tile(1,0,4);
        copy_tile(7,0,5);
        MATH((_llk_math_eltwise_unary_sfpu_params_(stencil_sum,0,VectorMode::RC_custom)));
        cb_pop_front(7,1);
#else
#if INK_NARROW_STATIC
        // Load all four input lags before selecting FP32 for the tap
        // rows. Preserve the unmodified current sample for the skip.
        reconfig_data_format_srca(0); copy_init(0);
        for (uint32_t lag=0;lag<4;++lag) copy_tile(0,lag,3+lag);
        reconfig_data_format_srca(1); copy_init(1);
        for (uint32_t lag=0;lag<4;++lag) {
            copy_tile(1,lag,2);
            mul_binary_tile_init();
            if (!lag) mul_binary_tile(3,2,0);
            else {
                mul_binary_tile(3+lag,2,1);
                add_binary_tile_init(); add_binary_tile(0,1,0);
            }
        }
        add_binary_tile_init(); add_binary_tile(0,3,0);
#else
        for(uint32_t step=0;step<4;++step) {
#ifdef DECODE_HEIGHT_SUM
            // The stock FP32 height reduction accumulates the four valid rows from high to low.
            const uint32_t lag=3-step;
#else
            const uint32_t lag=step;
#endif
            copy_tile(0,lag,1); copy_tile(1,lag,2);
#ifdef DYNAMIC_TAPS
            copy_tile(5,lag,3);
#if INK_COL_TAPS
            sfpu_add_bcast_col_init(); sfpu_add_bcast_col(2,3);
#else
            add_binary_tile_init(); add_binary_tile(2,3,2);
#endif
#endif
            mul_binary_tile_init();
            if(step==0) {
                mul_binary_tile(1,2,0);
            } else {
                mul_binary_tile(1,2,1);
                add_binary_tile_init(); add_binary_tile(0,1,0);
            }
        }
        copy_tile(0,0,1);
        add_binary_tile_init(); add_binary_tile(0,1,0);
#endif
        binop_with_scalar_tile_init(); mul_unary_tile(0,scale);
#ifdef ADD_RESIDUAL
        cb_wait_front(7,1); copy_tile(7,0,1); add_binary_tile_init(); add_binary_tile(1,0,0); cb_pop_front(7,1);
#endif
#endif
        tile_regs_commit(); tile_regs_wait();
        cb_reserve_back(2,1); pack_tile(0,2); tile_regs_release(); cb_push_back(2,1);
#ifdef DYNAMIC_TAPS
        cb_pop_front(5,4);
#endif
        cb_pop_front(0,4); cb_pop_front(1,4);
    }
}
