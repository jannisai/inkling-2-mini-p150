// SPDX-License-Identifier: MIT
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#if INK_COL_MIX
#include "api/compute/sfpu_binary_bcast.h"
#endif
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t depth=get_compile_time_arg_val(0),nq=get_compile_time_arg_val(1),cols=get_compile_time_arg_val(2);
    const uint32_t begin=get_arg_val<uint32_t>(0),end=get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(0,2); copy_init(0);
    for(uint32_t tile=begin;tile<end;++tile) {
        cb_wait_front(0,depth); cb_wait_front(1,nq*depth);
        for(uint32_t q=0;q<nq;++q) {
            tile_regs_acquire();
            for(uint32_t k=0;k<depth;++k) {
#if INK_COL_MIX
                const uint32_t state=k ? 1 : 0;
                copy_tile(0,k,state); copy_tile(1,q*depth+k,2);
                sfpu_mul_bcast_col_init(); sfpu_mul_bcast_col(state,2);
                if (k) { add_binary_tile_init(); add_binary_tile(0,1,0); }
#else
                copy_tile(0,k,1); copy_tile(1,q*depth+k,2);
                mul_binary_tile_init();
                if(k==0) mul_binary_tile(1,2,0);
                else { mul_binary_tile(1,2,1); add_binary_tile_init(); add_binary_tile(0,1,0); }
#endif
            }
            tile_regs_commit(); tile_regs_wait(); cb_reserve_back(2,1);
            pack_tile(0,2); tile_regs_release(); cb_push_back(2,1);
        }
        cb_pop_front(0,depth);
        if(tile+1==end || (tile+1)%cols==0) cb_pop_front(1,nq*depth);
    }
}
