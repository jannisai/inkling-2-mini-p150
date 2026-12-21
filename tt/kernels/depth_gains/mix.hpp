// SPDX-License-Identifier: MIT
#pragma once
#ifdef NARROW_HISTORY
#include "api/compute/reconfig_data_format.h"
#endif
// CB0 is a full unit-RMS row of the current block. CB8 holds stripes
// from prior blocks, CB9 the per-row softmax gains. Only the actual
// weighted mixtures leave the worker. Preserve the order of the SFPU
// multiplications and additions in the resident mixer.
#ifdef DEPTH_FOLD
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
namespace {
sfpi_inline sfpi::vFloat rounded_product(sfpi::vFloat x, sfpi::vFloat gain) {
    return __builtin_rvtt_sfpmad(x.get(), gain.get(), sfpi::vFloat(0.f).get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
}

// One FP32 destination half holds the gain tile and three states.
// After state 2, slot zero carries the partial sum into the next pass.
template<int n, bool start>
inline void fold_depth() {
    using sfpi::vFloat;
    using sfpi::dst_reg;
#pragma GCC unroll 8
    for (int b=0; b<8; ++b) {
        const int row = b / 4 * 16 + b % 4 * 2;
        const vFloat a = dst_reg[96 + row];
        const vFloat b1 = dst_reg[97 + row];
        const vFloat c = dst_reg[104 + row];
#pragma GCC unroll 4
        for (int j=0; j<4; ++j) {
            const int i = row + (j/2)*8 + j%2;
            vFloat s = dst_reg[i];
            if constexpr (start) {
                s = rounded_product(s,a) + rounded_product(dst_reg[32+i],b1);
                if constexpr (n == 3) s = s + rounded_product(dst_reg[64+i],c);
            } else {
                s = s + rounded_product(dst_reg[32+i],a);
                if constexpr (n == 2) s = s + rounded_product(dst_reg[64+i],b1);
            }
            dst_reg[i] = s;
        }
    }
}
}
#endif
#endif

template<uint32_t cols, uint32_t depth, uint32_t nq, uint32_t nt>
inline void apply_mix() {
    cb_reserve_back(11,cols);
    cb_push_back(11,cols);
    cb_wait_front(11,cols);
    cb_wait_front(9, nq*depth);
    copy_init(8);
#ifdef DEPTH_FOLD
    static_assert(nq == 1 && depth > 1 && depth <= 5);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
#endif
    for (uint32_t col=0; col<cols; col+=nt) {
        cb_wait_front(8, nt*(depth-1));
        cb_reserve_back(10, nq*nt);
        for (uint32_t q=0; q<nq; ++q) {
            for (uint32_t j=0; j<nt; ++j) {
                tile_regs_acquire();
#ifdef DEPTH_FOLD
                constexpr uint32_t n = depth < 3 ? depth : 3;
#ifdef NARROW_HISTORY
                reconfig_data_format_srca(8);
                copy_init(8);
#endif
                for (uint32_t k=0; k<n && k+1<depth; ++k) copy_tile(8,k*nt+j,k);
#ifdef NARROW_HISTORY
                reconfig_data_format_srca(9);
                copy_init(9);
#endif
                if constexpr (depth<=3) copy_tile(11,col+j,depth-1);
                copy_tile(9,0,3);
                MATH((_llk_math_eltwise_unary_sfpu_params_(fold_depth<n,true>,0,VectorMode::RC_custom)));
                if constexpr (depth > 3) {
                    if constexpr (depth == 5) {
#ifdef NARROW_HISTORY
                        reconfig_data_format_srca(8);
                        copy_init(8);
#endif
                        copy_tile(8,3*nt+j,1);
#ifdef NARROW_HISTORY
                        reconfig_data_format_srca(9);
                        copy_init(9);
#endif
                    }
                    copy_tile(11,col+j,depth-3);
                    copy_tile(9,1,3);
                    MATH((_llk_math_eltwise_unary_sfpu_params_(fold_depth<depth-3,false>,0,VectorMode::RC_custom)));
                }
#else
                for (uint32_t k=0; k<depth; ++k) {
                    const uint32_t at=k ? 1 : 0;
                    if (k+1<depth) copy_tile(8,k*nt+j,at);
                    else copy_tile(11,col+j,at);
                    copy_tile(9,q*depth+k,2);
                    sfpu_mul_bcast_col_init();
                    sfpu_mul_bcast_col(at,2);
                    if (k) { add_binary_tile_init(); add_binary_tile(0,1,0); }
                }
#endif
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0,10);
                tile_regs_release();
            }
        }
        cb_push_back(10,nq*nt);
        cb_pop_front(8,nt*(depth-1));
    }
    cb_pop_front(11,cols);
    cb_pop_front(0,cols);
    cb_pop_front(9,nq*depth);
}
