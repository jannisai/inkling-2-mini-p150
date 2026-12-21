// SPDX-License-Identifier: MIT
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
void kernel_main(){
    constexpr uint32_t kt=get_compile_time_arg_val(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,2);
    matmul_block_init(0,1,0,2,1,1);cb_wait_front(1,2*kt);
    for(uint32_t i=0;i<get_arg_val<uint32_t>(0);++i){
        cb_wait_front(0,kt);cb_reserve_back(2,2);tile_regs_acquire();
        for(uint32_t k=0;k<kt;++k)matmul_block(0,1,k,2*k,0,0,2,1,1);
        tile_regs_commit();tile_regs_wait();pack_tile(0,2);pack_tile(1,2);tile_regs_release();
        cb_push_back(2,2);cb_pop_front(0,kt);
    }
}
