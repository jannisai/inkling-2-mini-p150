// SPDX-License-Identifier: MIT
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t depth = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0, 2);
    copy_init(0);
    const uint32_t count = get_arg_val<uint32_t>(0);
    for (uint32_t tile = 0; tile < count; ++tile) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < depth; ++k) {
            cb_wait_front(0, 1);
            cb_wait_front(1, 1);
            copy_tile(0, 0, 1);
            copy_tile(1, 0, 2);
            mul_binary_tile_init();
            if (k == 0) {
                mul_binary_tile(1, 2, 0);
            } else {
                mul_binary_tile(1, 2, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            cb_pop_front(0, 1);
            cb_pop_front(1, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(2, 1);
        pack_tile(0, 2);
        tile_regs_release();
        cb_push_back(2, 1);
    }
}
