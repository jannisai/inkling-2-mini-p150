// SPDX-License-Identifier: MIT
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rdiv.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "../rms_fold.hpp"
#include "../wide_rms/spread.hpp"
#ifdef TRISC_MATH
#include "../message_tile/blend.hpp"
#include "../wide_rms/scale_six.hpp"
#endif

// Compute the gain in the same order as the standalone reductions.
template<uint32_t cb, uint32_t stripe>
inline void inverse_rms() {
    constexpr uint32_t inverse=get_compile_time_arg_val(0), eps=get_compile_time_arg_val(1);
    reconfig_data_format_srca(cb);
    copy_init(cb);
    pack_reconfig_data_format(3);
    cb_wait_front(cb,stripe);
    tile_regs_acquire();
    fold_square_triples<cb,72,stripe>();
    sfpu_reduce_init<PoolType::SUM,DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW>(0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0,inverse);
    add_unary_tile(0,eps);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(3,1);
    pack_tile(0,3);
    tile_regs_release();
    cb_push_back(3,1);
    cb_wait_front(3,1);
}

// The first projection is rescaled once per token, after the dot product.
template<uint32_t cb, bool last>
inline void controller() {
    constexpr uint32_t accum = last ? 5 : 4;
    inverse_rms<cb,6>();
    reconfig_data_format(1,cb);
    matmul_init(cb,1);
    tile_regs_acquire();
    for (uint32_t col=0;col<72;++col) {
        const uint32_t base=(last ? 144 : 0)+2*col;
        matmul_tiles(cb,1,col,base,0);
        matmul_tiles(cb,1,col,base+1,1);
    }
    reconfig_data_format_srca(3);
    copy_init(3);
    copy_tile(3,0,2);
    sfpu_mul_bcast_col_init();
    sfpu_mul_bcast_col(0,2);
    sfpu_mul_bcast_col(1,2);
    if constexpr (last) {
        cb_wait_front(4,2);
        add_binary_tile_init();
        for (uint32_t j=0;j<2;++j) {
            copy_tile(4,j,3);
            add_binary_tile(3,j,j);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(accum,2);
    pack_reconfig_data_format(accum);
    pack_tile(0,accum);
    pack_tile(1,accum);
    tile_regs_release();
    cb_push_back(accum,2);
    if constexpr (last) cb_pop_front(4,2);
    cb_pop_front(3,1);
}

inline void blend_columns() {
    // Do not return 0 and 6 to the reader. Publish separate views
    // for the blend, overwriting each input tile only after its last use.
    cb_reserve_back(10,72); cb_push_back(10,72);
    cb_reserve_back(11,72); cb_push_back(11,72);
    cb_wait_front(10,72); cb_wait_front(11,72);
    cb_wait_front(5,2);
    pack_reconfig_data_format(7);
    cb_reserve_back(7,72);
    for (uint32_t step=0; step<72; step+=6) {
        const uint32_t col = SHARED_GATES == 2 ? (step+6*get_arg_val<uint32_t>(2))%72 : step;
        cb_wait_front(8,24);
        // Two independent columns occupy the low and high four tiles of
        // FP32 Dest. Keep the original reduction and blend order in each.
        constexpr uint32_t width = PAIR_GATES ? 2 : 1;
        for (uint32_t j=0;j<6;j+=width) {
            reconfig_data_format<SrcOrder::Reverse>(5,8);
            matmul_block_init(5,8,0,2,1,1);
            tile_regs_acquire();
            for (uint32_t lane=0; lane<width; ++lane)
                for (uint32_t k=0; k<2; ++k)
                    matmul_block(5,8,k,4*(j+lane)+2*k,4*lane,0,2,1,1);
            reconfig_data_format_srca(10);
            copy_init(10);
#if COMPACT_INPUT
            // Switch unpack formats once per pair, after reading both residuals.
            for (uint32_t lane=0; lane<width; ++lane) copy_tile(10,col+j+lane,4*lane+2);
            reconfig_data_format_srca(11);
            copy_init(11);
            for (uint32_t lane=0; lane<width; ++lane) copy_tile(11,col+j+lane,4*lane+3);
#else
            for (uint32_t lane=0; lane<width; ++lane) {
                copy_tile(10,col+j+lane,4*lane+2);
                copy_tile(11,col+j+lane,4*lane+3);
            }
#endif
            tanh_tile_init();
            MATH((_llk_math_eltwise_unary_sfpu_params_(blend_strip, 0, VectorMode::RC_custom)));
#if PAIR_GATES
            MATH((_llk_math_eltwise_unary_sfpu_params_(blend_strip, 4, VectorMode::RC_custom)));
#endif
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t lane=0; lane<width; ++lane) {
#if SHARED_GATES == 2
                pack_tile<true>(4*lane,7,col+j+lane);
#else
                pack_tile(4*lane,7);
#endif
            }
            tile_regs_release();
        }
#if RECYCLE_ROW
        cb_pop_front(0,6);
#endif
        cb_pop_front(8,24);
    }
    cb_push_back(7,72);
    cb_pop_front(5,2);
    cb_pop_front(10,72);
    cb_pop_front(11,72);
#if !RECYCLE_ROW
    cb_pop_front(6,72);
#endif
}

inline void finish_norm() {
    inverse_rms<7,72>();
    const uint32_t address=get_tile_address(3,0);
    UNPACK((spread_column0(address,32)));
    (void)address;
    pack_reconfig_data_format(2);
    for (uint32_t i=0;i<72;i+=6) {
        cb_reserve_back(2,6);
        tile_regs_acquire();
        for (uint32_t j=0;j<6;++j) copy_tile(7,i+j,j);
        copy_tile(3,0,6);
        copy_tile(9,i/6,7);
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(scale_six,0,VectorMode::RC_custom)));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j=0;j<6;++j) pack_tile(j,2);
        tile_regs_release();
        cb_push_back(2,6);
    }
    cb_pop_front(7,72);
    cb_pop_front(3,1);
#if RECYCLE_ROW
    cb_pop_front(6,72);
#else
    cb_pop_front(0,72);
#endif
}

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,2);
    cb_wait_front(9,12);
    cb_wait_front(1,288);
    const uint32_t end=get_arg_val<uint32_t>(1);
    for (uint32_t row=get_arg_val<uint32_t>(0);row<end;++row) {
        controller<0,false>();
        controller<6,true>();
        blend_columns();
        finish_norm();
    }
    cb_pop_front(9,12);
    cb_pop_front(1,288);
}
