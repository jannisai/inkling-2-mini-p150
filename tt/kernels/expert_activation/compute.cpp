// SPDX-License-Identifier: MIT
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
void kernel_main() {
    compute_kernel_hw_startup(0,2);
    copy_init(0);
    uint32_t count=get_arg_val<uint32_t>(0);
    for (uint32_t i=0;i<count;++i) {
        cb_wait_front(0,2);
        tile_regs_acquire();
        copy_tile(0,0,0);
        copy_tile(0,0,1);
        copy_tile(0,1,2);
        binop_with_scalar_tile_init();
        mul_unary_tile(0,0x3e800000);  // 1/4
        mul_unary_tile(2,0x3d23d70a);  // 1/25
        tanh_tile_init();
        tanh_tile(0);
        tanh_tile(2);
        sigmoid_tile_init();
        sigmoid_tile(1);
        binop_with_scalar_tile_init();
        mul_unary_tile(0,0x40800000);  // 4
        mul_unary_tile(2,0x41c80000);  // 25
        mul_binary_tile_init();
        mul_binary_tile(0,1,0);
        mul_binary_tile(0,2,0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(2,1);
        pack_tile(0,2);
        tile_regs_release();
        cb_push_back(2,1);
        cb_pop_front(0,2);
    }
}
