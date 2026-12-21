// SPDX-License-Identifier: MIT
// Multi-query residual mixer for tile-interleaved FP32 states.
// Each state is staged once. The same column gain is consumed by
// every eight-wide vector in a band of four consecutive token rows.
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
namespace {
using namespace sfpi;

#if INK_PANEL_FOLD
sfpi_inline vFloat product(vFloat x, vFloat w) {
    return __builtin_rvtt_sfpmad(x.get(),w.get(),vFloat(0.f).get(),sfpi::SFPMAD_MOD1_OFFSET_NONE);
}

template<int q, bool first>
sfpi_inline void combine(int dst, vFloat x, vFloat w) {
    const vFloat term = product(x,w);
    if constexpr (first) dst_reg[q*32+dst] = term;
    else dst_reg[q*32+dst] = vFloat(dst_reg[q*32+dst]) + term;
}
#endif
template<int q, bool first>
sfpi_inline void apply_gain() {
    constexpr int src = 4 * 32;
    constexpr int gain = 5 * 32 + (q / 2) * 8 + q % 2;
#if !INK_PANEL_FOLD
    constexpr int tmp = 6 * 32;
#endif
    #pragma GCC unroll 8
    for (int b=0; b<8; ++b) {
        const int base = (b / 4) * 16 + (b % 4) * 2;
        const vFloat w = dst_reg[gain+base];
        #pragma GCC unroll 4
        for (int i=0; i<4; ++i) {
            const int col = base + (i / 2) * 8 + i % 2;
            vFloat v = dst_reg[src+col];
#if INK_PANEL_FOLD
            combine<q,first>(col,v,w);
#else
            const int out = q*32 + col;
            if constexpr (first) {
                dst_reg[out] = v * w;
            } else {
                // Keep the product rounding boundary before summation.
                dst_reg[tmp+col] = v * w;
                dst_reg[out] = vFloat(dst_reg[out]) + vFloat(dst_reg[tmp+col]);
            }
#endif
        }
    }
}

template<int queries, bool first>
inline void fold_states() {
#if INK_PANEL_FOLD == 2
    // Reuse the input vector across queries. Read the four gains
    // for this band of token rows once per strip.
#pragma GCC unroll 8
    for (int b=0; b<8; ++b) {
        const int row = b / 4 * 16 + b % 4 * 2;
        const vFloat a = dst_reg[160+row];
        const vFloat b1 = dst_reg[161+row];
        const vFloat c = dst_reg[168+row];
        const vFloat d = dst_reg[169+row];
#pragma GCC unroll 4
        for (int j=0; j<4; ++j) {
            const int i = row + (j/2)*8 + j%2;
            const vFloat x = dst_reg[128+i];
            combine<0,first>(i,x,a);
            if constexpr (queries > 1) combine<1,first>(i,x,b1);
            if constexpr (queries > 2) combine<2,first>(i,x,c);
            if constexpr (queries > 3) combine<3,first>(i,x,d);
        }
    }
#else
    apply_gain<0,first>();
    if constexpr (queries > 1) apply_gain<1,first>();
    if constexpr (queries > 2) apply_gain<2,first>();
    if constexpr (queries > 3) apply_gain<3,first>();
#endif
}
}
#define BLEND_STATES(lead) MATH((_llk_math_eltwise_unary_sfpu_params_(fold_states<nq,lead>, 0, VectorMode::RC_custom)))
#else
#define BLEND_STATES(lead)
#endif

void kernel_main() {
    constexpr uint32_t depth=get_compile_time_arg_val(0), nq=get_compile_time_arg_val(1), cols=get_compile_time_arg_val(2);
    static_assert(nq>=1 && nq<=4);
    const uint32_t begin=get_arg_val<uint32_t>(0), end=get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(0,2);
    copy_init(0);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused,DST_ACCUM_MODE>()));
    for(uint32_t tile=begin;tile<end;++tile) {
        cb_wait_front(0,depth);
        cb_wait_front(1,depth);
        cb_reserve_back(2,nq);
        tile_regs_acquire();
        for(uint32_t k=0;k<depth;++k) {
            copy_tile(0,k,4);
            copy_tile(1,k,5);
            if (k == 0) { BLEND_STATES(true); }
            else { BLEND_STATES(false); }
        }
        tile_regs_commit();
        tile_regs_wait();
        for(uint32_t q=0;q<nq;++q) pack_tile(q,2);
        tile_regs_release();
        cb_push_back(2,nq);
        cb_pop_front(0,depth);
        if(tile+1==end || (tile+1)%cols==0) cb_pop_front(1,depth);
    }
}
