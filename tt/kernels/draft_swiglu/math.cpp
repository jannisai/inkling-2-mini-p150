// SPDX-License-Identifier: MIT
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t n=get_arg_val<uint32_t>(3) - get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup(0,2);
    copy_init(0);
    for (uint32_t j=0; j<n; ++j) {
        cb_wait_front(0,2);
        tile_regs_acquire();
        copy_tile(0,0,0);
        silu_tile_init();
        silu_tile(0);
#ifdef ROUND_BF16
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(1,1);
        pack_tile(0,1);
        tile_regs_release();
        cb_push_back(1,1);
        cb_wait_front(1,1);
        tile_regs_acquire();
        copy_tile(1,0,0);
        cb_pop_front(1,1);
#endif
        copy_tile(0,1,1);
        mul_binary_tile_init();
        mul_binary_tile(0,1,0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(2,1);
        pack_tile(0,2);
        tile_regs_release();
        cb_push_back(2,1);
        cb_pop_front(0,2);
    }
}
