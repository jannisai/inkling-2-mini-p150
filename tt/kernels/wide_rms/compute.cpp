// SPDX-License-Identifier: MIT
#include <cstdint>

#include "api/compute/common.h"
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

#if defined(WIDE_BCAST_WEIGHT) || defined(WIDE_BCAST_GAIN)
#include "api/compute/sfpu_binary_bcast.h"
#endif

#include "spread.hpp"

#if INK_COMMON
#include "../worker_range.hpp"
#endif
#include "../rms_fold.hpp"

#if defined(RMS_SCALE_PANEL) && defined(TRISC_MATH)
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
#ifdef INK_RMS_SIX
#include "scale_six.hpp"
#else
namespace {
using sfpi::vFloat;
using sfpi::dst_reg;
template<int offset> void scale_by_column() {
    // Each vector in Dest contains four consecutive rows of eight columns.
    // The top/bottom faces have the same channels. Keep both half columns.
#pragma GCC unroll 32
    for(int i=0; i<32; ++i) {
        // Rows 0, 4, 8 and 12 occupy slots 0, 2, 4 and 6. Rows 16
        // and 20 are in the lower face pair at slots 16 and 18.
        constexpr int a=offset==0 ? 0 : 6;
        constexpr int b=offset==0 ? 2 : 16;
        constexpr int c=offset==0 ? 4 : 18;
        const int k=96+(i & 9);
        dst_reg[i]=vFloat(dst_reg[i])*vFloat(dst_reg[k+a]);
        dst_reg[32+i]=vFloat(dst_reg[32+i])*vFloat(dst_reg[k+b]);
        dst_reg[64+i]=vFloat(dst_reg[64+i])*vFloat(dst_reg[k+c]);
    }
}
}
#endif
#endif

void kernel_main() {
    constexpr uint32_t cols=get_compile_time_arg_val(0), inverse=get_compile_time_arg_val(1), eps=get_compile_time_arg_val(2);
#if INK_COMMON
    const auto range=InkWorkerRange::current();
    const uint32_t jobs=range.stop-range.first;
#else
    const uint32_t jobs=get_arg_val<uint32_t>(0);
#endif
    compute_kernel_hw_startup(0,1); copy_init(0);
#ifdef WIDE_WEIGHT
#ifdef RMS_SCALE_PANEL
    cb_wait_front(3,cols/6);
#else
    cb_wait_front(3,cols);
#endif
#endif
    for(uint32_t job=0;job<jobs;++job) {
        pack_reconfig_data_format(1);
        cb_wait_front(0,RMS_STRIPE);
        tile_regs_acquire();
#ifdef RMS_TRIPLES
        fold_square_triples<0,cols,RMS_STRIPE>();
#else
        copy_tile(0,0,0);
        mul_binary_tile_init(); mul_binary_tile(0,0,0);
        for(uint32_t i=1;i<cols;++i) {
            if constexpr (RMS_STRIPE < cols) {
                if (i % RMS_STRIPE == 0) cb_wait_front(0, i + RMS_STRIPE);
            }
            copy_tile(0,i,1); mul_binary_tile_init(); mul_binary_tile(1,1,1);
            add_binary_tile_init(); add_binary_tile(0,1,0);
        }
#endif
        sfpu_reduce_init<PoolType::SUM,DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW>(0);
        binop_with_scalar_tile_init(); mul_unary_tile(0,inverse); add_unary_tile(0,eps);
        rsqrt_tile_init(); rsqrt_tile(0);
        tile_regs_commit(); tile_regs_wait(); cb_reserve_back(1,1); pack_tile(0,1);
        tile_regs_release(); cb_push_back(1,1); cb_wait_front(1,1);
#ifndef WIDE_BCAST_GAIN
        const uint32_t addr=get_tile_address(1,0);
        UNPACK((spread_column0(addr,32)));
        (void)addr;
#endif
        pack_reconfig_data_format(2);
#ifdef INK_RMS_SIX
        for(uint32_t i=0; i<cols; i+=6) {
            cb_reserve_back(2, 6);
            tile_regs_acquire();
            for(uint32_t j=0; j<6; ++j) copy_tile(0,i+j,j);
            copy_tile(1,0,6);
            copy_tile(3,i/6,7);
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(scale_six,0,VectorMode::RC_custom)));
            tile_regs_commit();
            tile_regs_wait();
            for(uint32_t j=0; j<6; ++j) pack_tile(j,2);
            tile_regs_release();
            cb_push_back(2,6);
        }
#else
        for(uint32_t i=0;i<cols;i+=OUTPUT_GROUP) {
            cb_reserve_back(2,OUTPUT_GROUP);
            tile_regs_acquire();
            copy_tile(1,0,OUTPUT_GROUP);
#ifdef WIDE_BCAST_GAIN
            sfpu_mul_bcast_col_init();
#else
            mul_binary_tile_init();
#endif
            for(uint32_t j=0;j<OUTPUT_GROUP;++j) {
                copy_tile(0,i+j,j);
#ifdef WIDE_BCAST_GAIN
                sfpu_mul_bcast_col(j,OUTPUT_GROUP);
#else
                mul_binary_tile(j,OUTPUT_GROUP,j);
#endif
            }
#ifdef RMS_SCALE_PANEL
            copy_tile(3,i/6,3);
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            if(i%6==0) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(scale_by_column<0>,0,VectorMode::RC_custom)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(scale_by_column<3>,0,VectorMode::RC_custom)));
            }
#elif defined(WIDE_WEIGHT)
#ifdef WIDE_BCAST_WEIGHT
            sfpu_mul_bcast_row_init();
#elif defined(WIDE_BCAST_GAIN)
            mul_binary_tile_init();
#endif
            for(uint32_t j=0;j<OUTPUT_GROUP;++j) {
                copy_tile(3,i+j,OUTPUT_GROUP);
#ifdef WIDE_BCAST_WEIGHT
                sfpu_mul_bcast_row(j,OUTPUT_GROUP);
#else
                mul_binary_tile(j,OUTPUT_GROUP,j);
#endif
            }
#endif
            tile_regs_commit(); tile_regs_wait();
            for(uint32_t j=0;j<OUTPUT_GROUP;++j) pack_tile(j,2);
            tile_regs_release(); cb_push_back(2,OUTPUT_GROUP);
        }
#endif
        cb_pop_front(0,cols); cb_pop_front(1,1);
    }
}
