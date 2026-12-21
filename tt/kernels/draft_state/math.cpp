// SPDX-License-Identifier: MIT
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "../draft_precision.hpp"
#include "llk_sfpu/ckernel_sfpu_tanh.h"
#include "llk_sfpu/ckernel_sfpu_sigmoid.h"
namespace {
using namespace sfpi;
using draft_precision::bf;
using draft_precision::bf_sum;
// One row spans the low and high lanes of two faces.
template<int N>
void inputs() {
#pragma GCC unroll 3
    for (int i=0; i<N; ++i) {
#pragma GCC unroll 4
        for (int j=0; j<4; ++j) {
            const int v=32*i+8*(j/2)+j%2;
            dst_reg[v] = bf(vFloat(dst_reg[v])+vFloat(dst_reg[v+32*N]));
        }
    }
}
// Use the stock BF16 SFPU functions explicitly. The destination register
// file is FP32, which otherwise selects a different approximation.
void activations() {
    ckernel::sfpu::tanh_init<false,false>();
#pragma GCC unroll 4
    for (int j=0; j<4; ++j) {
        const int v=8*(j/2)+j%2;
        dst_reg[v] = bf(ckernel::sfpu::_sfpu_tanh_polynomial_(dst_reg[v]));
#ifndef LAST_OFFER
        dst_reg[32+v] = bf(ckernel::sfpu::_sfpu_tanh_polynomial_(dst_reg[32+v]));
#endif
    }
}
#ifndef LAST_OFFER
// Same Blackhole binary arithmetic as logit_softcap. In particular,
// the alignment rounding in 1-gate is visible in later proposals.
void mix() {
    ckernel::sfpu::sigmoid_init<false>();
#pragma GCC unroll 4
    for (int j=0; j<4; ++j) {
        const int v=8*(j/2)+j%2;
        vFloat gate=bf(ckernel::sfpu::_sfpu_sigmoid_<false>(dst_reg[64+v]));
        vFloat candidate=bf(dst_reg[32+v]);
        vFloat prev=dst_reg[96+v];
        dst_reg[32+v] = bf_sum(bf(gate*prev),bf(bf_sum(vFloat(1.0f),-gate)*candidate));
    }
}
#endif
}
#endif
void kernel_main() {
#ifdef LAST_OFFER
    constexpr uint32_t n=1, result=1;
#else
    constexpr uint32_t n=3, result=2;
#endif
    compute_kernel_hw_startup(0,2);
    copy_init(0);
    cb_wait_front(0,2*n);
    tile_regs_acquire();
    for (uint32_t i=0; i<2*n; ++i) copy_tile(0,i,i);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused,DST_ACCUM_MODE>()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(inputs<n>,0,VectorMode::RC_custom)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(activations,0,VectorMode::RC_custom)));
#ifndef LAST_OFFER
    cb_wait_front(1,1);
    reconfig_data_format_srca(1);
    copy_init(1);
    copy_tile(1,0,3);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused,DST_ACCUM_MODE>()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(mix,0,VectorMode::RC_custom)));
    cb_pop_front(1,1);
#endif
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(2,result);
    for (uint32_t i=0; i<result; ++i) pack_tile(i,2);
    tile_regs_release();
    cb_push_back(2,result);
    cb_pop_front(0,2*n);
}
