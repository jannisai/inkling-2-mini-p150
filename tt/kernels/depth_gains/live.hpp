// SPDX-License-Identifier: MIT
#pragma once
#include "api/compute/eltwise_unary/rdiv.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "../wide_rms/spread.hpp"

#include "../rms_fold.hpp"

// Match wide_rms' order across columns and the SFPU reduction within a
// tile. CB3 holds the inverse until the last group, then softmax reuses it.
// CB0 remains live through the projection and is released by the writer.
template <uint32_t cols>
inline void normalize_for_panel() {
    static_assert(cols == 72);
    constexpr uint32_t inverse = get_compile_time_arg_val(3);
    constexpr uint32_t eps = get_compile_time_arg_val(4);
#ifdef RMS_STRIPE
    cb_wait_front(7, RMS_STRIPE);
#else
    cb_wait_front(7, cols);
#endif
    copy_init(7);
    tile_regs_acquire();
#ifdef RMS_STRIPE
    fold_square_triples<7,cols,RMS_STRIPE>();
#elif defined(RMS_TRIPLES)
    fold_square_triples<7,cols>();
#else
    copy_tile(7, 0, 0);
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 0);
    for (uint32_t i=1; i<cols; ++i) {
        copy_tile(7, i, 1);
        mul_binary_tile_init();
        mul_binary_tile(1, 1, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
#endif
    sfpu_reduce_init<PoolType::SUM,DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW>(0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inverse);
    add_unary_tile(0, eps);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(3,1);
    pack_tile(0,3);
    tile_regs_release();
    cb_push_back(3,1);
    cb_wait_front(3,1);
    const uint32_t at = get_tile_address(3,0);
    UNPACK((spread_column0(at,32)));
    (void)at;
    cb_reserve_back(0,cols);
    for (uint32_t i=0; i<cols; i+=3) {
        tile_regs_acquire();
        copy_tile(3,0,3);
        mul_binary_tile_init();
        for (uint32_t j=0; j<3; ++j) {
            copy_tile(7,i+j,j);
            mul_binary_tile(j,3,j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j=0; j<3; ++j) pack_tile(j,0);
        tile_regs_release();
    }
    cb_push_back(0,cols);
#ifndef INPLACE_UNIT
    cb_pop_front(7,cols);
#endif
    cb_pop_front(3,1);
}
