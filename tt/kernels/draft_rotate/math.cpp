// SPDX-License-Identifier: MIT
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    compute_kernel_hw_startup(0, 2);
    const uint32_t count = get_arg_val<uint32_t>(0);
    for (uint32_t j = 0; j < count; ++j) {
        cb_wait_front(0, 2);
        cb_wait_front(1, 2);
        tile_regs_acquire();
        reconfig_data_format_srca(0);
        copy_init(0);
        copy_tile(0, 0, 0);
        copy_tile(0, 1, 1);
        reconfig_data_format_srca(1);
        copy_init(1);
        copy_tile(1, 0, 2);
        copy_tile(1, 1, 3);
        mul_binary_tile_init();
        mul_binary_tile(1, 3, 4);
        mul_binary_tile(0, 3, 5);
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 2, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 4, 0);
        add_binary_tile_init();
        add_binary_tile(1, 5, 1);
        typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
        typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(0);
        typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(1);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(2, 2);
        pack_tile(0, 2);
        pack_tile(1, 2);
        tile_regs_release();
        cb_push_back(2, 2);
        cb_pop_front(0, 2);
        cb_pop_front(1, 2);
    }
}
