// SPDX-License-Identifier: MIT
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "../range_dual/activation_order.hpp"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tile_move_copy.h"
#ifdef FUSED_SWIGLU
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#endif
#ifndef INK_PREFETCH
#define INK_PREFETCH 0
#endif
// INK_PROBE (measurement only, see fused_dual/matmul.cpp): 2 or 4 skip the products.
#ifndef INK_PROBE
#define INK_PROBE 0
#endif
void kernel_main() {
    constexpr uint32_t kt = get_compile_time_arg_val(0), strip = get_compile_time_arg_val(1);

    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,2);
    constexpr uint32_t group=get_compile_time_arg_val(2);
    cb_wait_front(4,1); const uint32_t count=read_tile_value(4,0,0); cb_pop_front(4,1);
    matmul_block_init(0,1,0,group,1,1);
#if INK_DOWN_ROW
    pack_untilize_dest_init<group,strip>(2);
#endif
    constexpr uint32_t out_pages=INK_DOWN_ROW ? 32 : strip;
#if INK_PREFETCH
    // A run's weights stay at the front for all of its blocks (reader.cpp hands them over at its first block).
    cb_wait_front(12,1);
#endif
    for(uint32_t i=0;i<count;++i) {
#if INK_PREFETCH
        if(read_tile_value(12,0,i)) {
            if(i) { cb_pop_front(1,kt/2*strip); cb_pop_front(5,kt/2*strip); }
            cb_wait_front(1,kt/2*strip); cb_wait_front(5,kt/2*strip);
        }
        cb_wait_front(0,kt); cb_reserve_back(2,out_pages);
#else
        cb_wait_front(0,kt); cb_wait_front(1,kt/2*strip); cb_wait_front(5,kt/2*strip); cb_reserve_back(2,out_pages);
#endif
        for(uint32_t start=0;start<strip;start+=group) {
            tile_regs_acquire();
#if INK_PROBE != 2 && INK_PROBE != 4
            for(uint32_t k=0;k<kt/2;++k)
                matmul_block(0,1,ink_activation_tile<kt>(k),k*strip+start,0,0,group,1,1);
            for(uint32_t k=0;k<kt/2;++k)
                matmul_block(0,5,ink_activation_tile<kt>(k+kt/2),k*strip+start,0,0,group,1,1);
#endif
            tile_regs_commit(); tile_regs_wait();
#if INK_DOWN_ROW
            pack_untilize_dest<group,strip>(2,1,start/group);
#else
            for(uint32_t j=0;j<group;++j) pack_tile(j,2);
#endif
            tile_regs_release();
        }
#if INK_PREFETCH
        cb_push_back(2,out_pages); cb_pop_front(0,kt);
#else
        cb_push_back(2,out_pages); cb_pop_front(0,kt); cb_pop_front(1,kt/2*strip); cb_pop_front(5,kt/2*strip);
#endif
    }
#if INK_PREFETCH
    if(count) { cb_pop_front(1,kt/2*strip); cb_pop_front(5,kt/2*strip); }
    cb_pop_front(12,1);
#endif
}
