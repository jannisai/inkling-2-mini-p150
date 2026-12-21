// SPDX-License-Identifier: MIT
#include <cstdint>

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

#include "../rms_fold.hpp"
#ifdef RMS_DEST
#include "api/compute/sfpu_binary_bcast.h"
#endif

inline void spread_column0(uint32_t tile_addr, uint32_t n_rows) {
    volatile uint32_t* const tile = reinterpret_cast<volatile uint32_t*>(tile_addr);
    for (uint32_t r = 0; r < n_rows; ++r) {
        volatile uint32_t* const left = tile + (2 * (r >> 4)) * 256 + (r & 15) * 16;
        const uint32_t v = left[0];
        for (uint32_t k = 1; k < 16; ++k) {
            left[k] = v;
        }
        for (uint32_t k = 0; k < 16; ++k) {
            left[256 + k] = v;
        }
    }
}

void kernel_main() {
    constexpr uint32_t cols=get_compile_time_arg_val(0), inverse=get_compile_time_arg_val(1), eps=get_compile_time_arg_val(2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,2);
#if INK_RESIDENT && !defined(WRITER_PANEL)
    cb_wait_front(1,4*cols);
#endif
    for(uint32_t job=0;job<get_arg_val<uint32_t>(0);++job) {

        for(uint32_t s=0;s<2;++s) {
#if INK_RESIDENT
        reconfig_data_format_srca(0);
#endif
        copy_init(0); pack_reconfig_data_format(3);
#ifdef RMS_STRIPE
        cb_wait_front(0,RMS_STRIPE);
#else
        cb_wait_front(0,cols);
#endif
        tile_regs_acquire();
#ifdef RMS_STRIPE
        fold_square_triples<0,cols,RMS_STRIPE>();
#elif defined(RMS_TRIPLES)
        fold_square_triples<0,cols>();
#else
        copy_tile(0,0,0);
        mul_binary_tile_init(); mul_binary_tile(0,0,0);
        for(uint32_t i=1;i<cols;++i) {
            copy_tile(0,i,1); mul_binary_tile_init(); mul_binary_tile(1,1,1);
            add_binary_tile_init(); add_binary_tile(0,1,0);
        }
#endif
        sfpu_reduce_init<PoolType::SUM,DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW>(0);
        binop_with_scalar_tile_init(); mul_unary_tile(0,inverse); add_unary_tile(0,eps);
        rsqrt_tile_init(); rsqrt_tile(0);
        tile_regs_commit(); tile_regs_wait(); cb_reserve_back(3,1); pack_tile(0,3);
        tile_regs_release(); cb_push_back(3,1); cb_wait_front(3,1);
#ifndef RMS_DEST
        const uint32_t addr=get_tile_address(3,0);
        UNPACK((spread_column0(addr,32)));
        (void)addr;
#endif
#if INK_RESIDENT
        reconfig_data_format(1,0);
#ifdef WRITER_PANEL
        cb_wait_front(1,4*cols);
#endif
#endif
        matmul_init(0,1);
        tile_regs_acquire();
#if INK_RESIDENT
        for (uint32_t col=0;col<cols;++col)
            for (uint32_t rank=0;rank<RANK_TILES;++rank)
                matmul_tiles(0,1,col,(s*cols+col)*RANK_TILES+rank,rank);
#else
        for(uint32_t base=0;base<cols;base+=8) {
            cb_wait_front(1,8*RANK_TILES);
            for(uint32_t j=0;j<8;++j) for(uint32_t k=0;k<RANK_TILES;++k)
                matmul_tiles(0,1,base+j,j*RANK_TILES+k,k);
            cb_pop_front(1,8*RANK_TILES);
        }
#endif
#ifdef RMS_DEST
        // Keep the controller's two output tiles in Dest. The scale in
        // column 0 is the reciprocal norm for the corresponding row.
        reconfig_data_format_srca(3);
        copy_init(3);
        copy_tile(3,0,2);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0,2);
        sfpu_mul_bcast_col(1,2);
        if (s) {
            cb_wait_front(5,2);
            add_binary_tile_init();
            for(uint32_t rank=0;rank<2;++rank) {
                copy_tile(5,rank,3);
                add_binary_tile(3,rank,rank);
            }
        }
        tile_regs_commit(); tile_regs_wait();
        if (!s) {
            cb_reserve_back(5,2);
            pack_reconfig_data_format(5);
            pack_tile(0,5); pack_tile(1,5);
            cb_push_back(5,2);
        } else {
            cb_reserve_back(2,2);
            pack_reconfig_data_format(2);
            pack_tile(0,2); pack_tile(1,2);
            cb_push_back(2,2);
            cb_pop_front(5,2);
        }
        tile_regs_release();
        cb_pop_front(0,cols);
        cb_pop_front(3,1);
#else
        tile_regs_commit(); tile_regs_wait(); cb_reserve_back(4,RANK_TILES);
        pack_reconfig_data_format(4); for(uint32_t k=0;k<RANK_TILES;++k)pack_tile(k,4); tile_regs_release();
        cb_push_back(4,RANK_TILES); cb_pop_front(0,cols); cb_wait_front(4,RANK_TILES);
        for(uint32_t k=0;k<RANK_TILES;++k) {
#if INK_RESIDENT
        reconfig_data_format_srca(4);
#endif
        copy_init(4); tile_regs_acquire();
        copy_tile(4,k,0); copy_tile(3,0,1);
        mul_binary_tile_init(); mul_binary_tile(0,1,0);
        if(s==0) {
            tile_regs_commit(); tile_regs_wait(); cb_reserve_back(5,1);
            pack_reconfig_data_format(5); pack_tile(0,5); tile_regs_release(); cb_push_back(5,1);
        } else {
            cb_wait_front(5,1); copy_tile(5,0,1);
            add_binary_tile_init(); add_binary_tile(1,0,0);
            tile_regs_commit(); tile_regs_wait(); cb_reserve_back(2,1);
            pack_reconfig_data_format(2); pack_tile(0,2); tile_regs_release(); cb_push_back(2,1);
            cb_pop_front(5,1);
        }
        }
        cb_pop_front(3,1); cb_pop_front(4,RANK_TILES);
#endif
        }
    }
}
