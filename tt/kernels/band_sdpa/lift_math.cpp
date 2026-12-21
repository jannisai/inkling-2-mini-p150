// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
void kernel_main(){
    constexpr uint32_t strip=get_compile_time_arg_val(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,2);
    cb_wait_front(1,(16/INK_FOLD+INK_LIFT_BIAS)*strip);matmul_block_init(0,1,0,strip,1,1);
    for(uint32_t g=0;g<get_arg_val<uint32_t>(0);++g){
        constexpr uint32_t kt=16/INK_FOLD;
        cb_wait_front(0,kt+INK_LIFT_BIAS);cb_reserve_back(2,strip);tile_regs_acquire();
        for(uint32_t k=0;k<kt+INK_LIFT_BIAS;++k)matmul_block(0,1,k,k*strip,0,0,strip,1,1);
        tile_regs_commit();tile_regs_wait();
        for(uint32_t j=0;j<strip;++j)pack_tile(j,2);
        tile_regs_release();cb_push_back(2,strip);cb_pop_front(0,kt+INK_LIFT_BIAS);
    }
}
