// SPDX-License-Identifier: MIT
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#ifdef LIVE_UNIT
#include "live.hpp"
#ifdef DEPTH_MIX
#include "api/compute/sfpu_binary_bcast.h"
#include "mix.hpp"
#endif
#endif
template<uint32_t cb>
inline void save(uint32_t index) {
    tile_regs_commit(); tile_regs_wait(); pack_tile<true>(0,cb,index); tile_regs_release();
}
void kernel_main() {
    constexpr uint32_t depth=get_compile_time_arg_val(0),cols=get_compile_time_arg_val(1),scale=get_compile_time_arg_val(2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,4);
#if !defined(WRITER_PANEL) || !defined(LIVE_UNIT)
    cb_wait_front(1,cols);
#endif
    for(uint32_t job=0;job<get_arg_val<uint32_t>(0);++job) {
#ifdef RAW_SCORES
        cb_wait_front(0,cols);
        cb_reserve_back(2,1);
        matmul_init(0,1);
        tile_regs_acquire();
        for (uint32_t k=0;k<cols;++k) matmul_tiles(0,1,k,k,0);
        binop_with_scalar_tile_init(); mul_unary_tile(0,scale);
        save<2>(0); cb_pop_front(0,cols);
        cb_push_back(2,1);
#else
#ifdef LIVE_UNIT
        normalize_for_panel<cols>();
#ifdef WRITER_PANEL
        cb_wait_front(1,cols);
#endif
#endif
        cb_reserve_back(4,depth); matmul_init(0,1);
#ifdef PAST_SCORES
        // Only the last (mutable) state needs its projection. Copy the
        // other scaled dot products to slots 0..depth-2 in logical order.
        cb_wait_front(0,cols); tile_regs_acquire();
        for(uint32_t k=0;k<cols;++k) matmul_tiles(0,1,k,k,0);
        binop_with_scalar_tile_init(); mul_unary_tile(0,scale);
        save<4>(depth-1);
#ifndef LIVE_UNIT
        cb_pop_front(0,cols);
#endif
        cb_wait_front(6,depth-1); copy_init(6);
        for(uint32_t d=0;d<depth-1;++d) {
            tile_regs_acquire(); copy_tile(6,d,0); save<4>(d);
        }
        cb_pop_front(6,depth-1);
#else
        for(uint32_t d=0;d<depth;++d) {
            cb_wait_front(0,cols); tile_regs_acquire();
            for(uint32_t k=0;k<cols;++k) matmul_tiles(0,1,k,k,0);
            binop_with_scalar_tile_init(); mul_unary_tile(0,scale);
            save<4>(d); cb_pop_front(0,cols);
        }
#endif
        cb_push_back(4,depth); cb_wait_front(4,depth); copy_init(4);
        cb_reserve_back(3,1); tile_regs_acquire(); copy_tile(4,0,0);
        for(uint32_t d=1;d<depth;++d) {copy_tile(4,d,1); binary_max_tile_init(); binary_max_tile(0,1,0);}
        save<3>(0); cb_push_back(3,1); cb_wait_front(3,1);
        cb_reserve_back(5,depth);
        for(uint32_t d=0;d<depth;++d) {
            tile_regs_acquire(); copy_tile(4,d,0); copy_tile(3,0,1);
            sub_binary_tile_init(); sub_binary_tile(0,1,0); exp_tile_init<false>(); exp_tile<false>(0);
            save<5>(d);
        }
        cb_pop_front(3,1); cb_pop_front(4,depth); cb_push_back(5,depth); cb_wait_front(5,depth);
        cb_reserve_back(3,1); tile_regs_acquire(); copy_tile(5,0,0);
        for(uint32_t d=1;d<depth;++d) {copy_tile(5,d,1); add_binary_tile_init(); add_binary_tile(0,1,0);}
        recip_tile_init(); recip_tile(0); save<3>(0); cb_push_back(3,1); cb_wait_front(3,1);
        cb_reserve_back(2,depth);
        for(uint32_t d=0;d<depth;++d) {
            tile_regs_acquire(); copy_tile(5,d,0); copy_tile(3,0,1); mul_binary_tile_init(); mul_binary_tile(0,1,0);
            save<2>(d);
        }
        cb_push_back(2,depth); cb_pop_front(3,1); cb_pop_front(5,depth);
#ifdef DEPTH_MIX
        apply_mix<cols,depth,DEPTH_MIX,DEPTH_STRIPE>();
#ifdef NARROW_HISTORY
        // The final copy from CB9 leaves an unpack-to-Dest FP32 format
        // in SrcA. The next token tile needs the two FPU input formats.
        reconfig_data_format(1,0);
#endif
#ifdef INPLACE_UNIT
        // CB7 aliases CB0 and CB11 until the last mixed stripe has
        // consumed the normalized panel. Only then allow another read.
        cb_pop_front(7,cols);
#endif
#endif
#endif
    }
}
