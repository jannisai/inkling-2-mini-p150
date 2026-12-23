// SPDX-License-Identifier: MIT
// One BF16 source tile per worker contains the current rows of up to
// sixteen pairs of heads. On the original path use the normal packer.
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t cb = get_arg_val<uint32_t>(0) ? 5 : 1;
    compute_kernel_hw_startup(0, cb);
    if (get_arg_val<uint32_t>(1)) {
        cb_wait_front(0,1);
        cb_pop_front(0,1);
        return;
    }
    copy_init(0);
    cb_wait_front(0, 1);
    tile_regs_acquire();
    copy_tile(0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb, 1);
    pack_tile(0, cb);
    cb_push_back(cb, 1);
    tile_regs_release();
    cb_pop_front(0, 1);
}
