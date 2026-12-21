// SPDX-License-Identifier: MIT
// Pack full source tiles directly into the device's BFP8 format.
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    for (uint32_t group = 0; group < 5; ++group) {
        cb_wait_front(0, 4);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) copy_tile(0, i, i);
        tile_regs_commit();
        cb_pop_front(0, 4);
        cb_reserve_back(16, 4);
        tile_regs_wait();
        for (uint32_t i = 0; i < 4; ++i) pack_tile(i, 16);
        tile_regs_release();
        cb_push_back(16, 4);
    }
}
