// SPDX-License-Identifier: MIT
#include "api/compute/common.h"
#include "api/compute/reg_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

#ifdef INK_CONV_SHARED
#include "dispatch.hpp"
#endif
void kernel_main() {
    compute_kernel_hw_startup(0, 2);
    copy_init(0);
#ifdef INK_CONV_SHARED
    const auto range = conv_range(0);
    const uint32_t columns = range.stop - range.first;
#else
    const uint32_t columns = get_arg_val<uint32_t>(0);
#endif
    for (uint32_t column = 0; column < columns; ++column) {
        cb_wait_front(0, 4);
        cb_wait_front(1, 4);
        tile_regs_acquire();
        for (uint32_t tap = 0; tap < 4; ++tap) {
            copy_tile(0, tap, 1);
            copy_tile(1, tap, 2);
            mul_binary_tile_init();
            if (tap == 0) {
                mul_binary_tile(1, 2, 0);
            } else {
                mul_binary_tile(1, 2, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        }
#ifdef ADD_RESIDUAL
        cb_wait_front(7,1);
        copy_tile(7,0,1);
        add_binary_tile_init(); add_binary_tile(1,0,0);
        cb_pop_front(7,1);
#endif
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(2, 1);
        pack_tile(0, 2);
        tile_regs_release();
        cb_push_back(2, 1);
        cb_pop_front(0, 4);
        cb_pop_front(1, 4);
    }
}
