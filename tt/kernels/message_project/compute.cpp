// SPDX-License-Identifier: MIT
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,4);
    for(uint32_t i=0;i<get_arg_val<uint32_t>(0);++i) {
        cb_wait_front(0,2); cb_wait_front(1,4);
        reconfig_data_format<SrcOrder::Reverse>(0,1);
        matmul_block_init(0,1,0,2,1,1); tile_regs_acquire();
        for(uint32_t k=0;k<2;++k) matmul_block(0,1,k,2*k,0,0,2,1,1);
        tile_regs_commit(); tile_regs_wait(); cb_reserve_back(4,2);
        pack_tile(0,4); pack_tile(1,4); tile_regs_release(); cb_push_back(4,2);
        cb_pop_front(0,2); cb_pop_front(1,4);
        cb_wait_front(4,2); cb_wait_front(3,2);
        reconfig_data_format_srca(4);
        copy_init(4); tile_regs_acquire();
        copy_tile(4,0,0); copy_tile(4,1,1); copy_tile(3,0,2); copy_tile(3,1,3);
        tanh_tile_init(); tanh_tile(0); tanh_tile(1);
        mul_binary_tile_init(); mul_binary_tile(0,2,0); mul_binary_tile(1,3,1);
        sub_binary_tile_init(); sub_binary_tile(2,0,0);
        add_binary_tile_init(); add_binary_tile(0,1,0);
        tile_regs_commit(); tile_regs_wait(); cb_reserve_back(2,1);
        pack_tile(0,2); tile_regs_release(); cb_push_back(2,1);
        cb_pop_front(4,2); cb_pop_front(3,2);
    }
}
