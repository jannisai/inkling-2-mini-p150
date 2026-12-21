// SPDX-License-Identifier: MIT
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"

#if defined(TRISC_MATH) && defined(INKLING_BH_PHASE02) && !defined(INKLING_BH_PHASE02_AVAILABLE)
#error "BFP4 phase selection needs the pinned P150 image built with INKLING_BUILD_BFP4_PHASE02=1"
#endif

void kernel_main() {
    constexpr uint32_t kt=get_compile_time_arg_val(0), strip=get_compile_time_arg_val(1), block=get_compile_time_arg_val(2);
#ifdef LIVE_COUNT
    cb_wait_front(4,1);
    const uint32_t tasks=read_tile_value(4,0,0);
    cb_pop_front(4,1);
#else
    const uint32_t tasks=get_arg_val<uint32_t>(0);
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,2);
    matmul_block_init(0,1,0,strip,1,1);
    for (uint32_t task=0;task<tasks;++task) {
        cb_wait_front(0,kt);
        tile_regs_acquire();
        for (uint32_t k=0;k<kt;k+=block) {
            cb_wait_front(1,block*strip);
#ifndef READ_ONLY
            for (uint32_t u=0;u<block;++u)
                matmul_block(0,1,k+u,u*strip,0,0,strip,1,1);
#else
            if(k==0){copy_init(0);for(uint32_t j=0;j<strip;++j)copy_tile(0,0,j);}
#endif
            cb_pop_front(1,block*strip);
        }
        tile_regs_commit();tile_regs_wait();
        cb_reserve_back(2,strip);
        for (uint32_t j=0;j<strip;++j) pack_tile<true>(j,2,j);
        tile_regs_release();cb_push_back(2,strip);
#ifdef WRITER_FEEDS_DOWN
        // Three consecutive output strips consume the same activation bank.
        if ((task % 3) == 2) cb_pop_front(0,kt);
#elif !defined(SHARED_INPUT) && !defined(RESIDENT_SLOT)
        cb_pop_front(0,kt);
#endif
    }
#if defined(SHARED_INPUT) || defined(RESIDENT_SLOT)
    if (tasks) cb_pop_front(0,kt);
#endif
}
