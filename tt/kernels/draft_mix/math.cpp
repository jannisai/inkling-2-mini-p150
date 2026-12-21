// SPDX-License-Identifier: MIT
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace {
using namespace sfpi;

// Exactly the BF16 rounding point between the target and the proposal network.
sfpi_inline vFloat round_input(vFloat x) {
    vInt a = as<vInt>(x);
    vInt low_bit = as<vInt>(as<vUInt>(x) >> 16) & 1;
    a = a + 0x7fff;
    a = a + low_bit;
    return as<vFloat>(a & 0xffff0000);
}
template<int q>
inline void mixture() {
    const vFloat c0 = as<vFloat>(vUInt(get_compile_time_arg_val(q*4)));
    const vFloat c1 = as<vFloat>(vUInt(get_compile_time_arg_val(q*4+1)));
    const vFloat c2 = as<vFloat>(vUInt(get_compile_time_arg_val(q*4+2)));
    const vFloat c3 = as<vFloat>(vUInt(get_compile_time_arg_val(q*4+3)));
    #pragma GCC unroll 32
    for (int u=0; u<32; ++u) {
        // Keep each multiply separate from the following sum as in
        // the reference. The destination slot doubles as product scratch.
        constexpr int out = (4+q)*32;
        dst_reg[out+u] = vFloat(dst_reg[u]) * c0;
        vFloat total = dst_reg[out+u];
        dst_reg[out+u] = vFloat(dst_reg[32+u]) * c1;
        total = total + vFloat(dst_reg[out+u]);
        dst_reg[out+u] = vFloat(dst_reg[64+u]) * c2;
        total = total + vFloat(dst_reg[out+u]);
        dst_reg[out+u] = vFloat(dst_reg[96+u]) * c3;
        total = total + vFloat(dst_reg[out+u]);
        dst_reg[(4+q)*32+u] = total;
    }
}

inline void rounded() {
    #pragma GCC unroll 128
    for (int u=0; u<128; ++u) dst_reg[u] = round_input(vFloat(dst_reg[u]));
}

}  // namespace
#define DRAFT_SFPU(function) MATH((_llk_math_eltwise_unary_sfpu_params_(function, 0, VectorMode::RC_custom)))
#else
#define DRAFT_SFPU(function)
#endif

void kernel_main() {
    compute_kernel_hw_startup(0,2);
    copy_init(0);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused,DST_ACCUM_MODE>()));
    for (uint32_t t=0; t<get_arg_val<uint32_t>(0); ++t) {
        cb_wait_front(0,4);
        tile_regs_acquire();
        for (uint32_t k=0;k<4;++k) copy_tile(0,k,k);
#ifndef TAPS_BF16
        DRAFT_SFPU(rounded);
#endif
        DRAFT_SFPU(mixture<0>);
        DRAFT_SFPU(mixture<1>);
        DRAFT_SFPU(mixture<2>);
        DRAFT_SFPU(mixture<3>);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(2,4);
        for (uint32_t k=0;k<4;++k) pack_tile(4+k,2);
        tile_regs_release();
        cb_push_back(2,4);
        cb_pop_front(0,4);
    }
}
