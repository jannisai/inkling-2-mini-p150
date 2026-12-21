// SPDX-License-Identifier: MIT
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reg_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"

void kernel_main() {
    compute_kernel_hw_startup(0,2);
    copy_init(0);
    const uint32_t count=get_arg_val<uint32_t>(0);
#ifdef HEAD_STRIPE
    // Retain both the FP32 gates and the BF16 SDPA output in FP32 Dest.
    // Match the previous sigmoid, multiply and pack order.
    for (uint32_t i=0; i<count; i+=HEAD_STRIPE) {
        cb_wait_front(0,HEAD_STRIPE);
        cb_wait_front(1,HEAD_STRIPE);
        tile_regs_acquire();
        reconfig_data_format_srca(0);
        copy_init(0);
        for (uint32_t j=0; j<HEAD_STRIPE; ++j) copy_tile(0,j,HEAD_STRIPE+j);
        reconfig_data_format_srca(1);
        copy_init(1);
        for (uint32_t j=0; j<HEAD_STRIPE; ++j) copy_tile(1,j,j);
        sigmoid_tile_init();
        for (uint32_t j=0; j<HEAD_STRIPE; ++j) sigmoid_tile(HEAD_STRIPE+j);
        mul_binary_tile_init();
        for (uint32_t j=0; j<HEAD_STRIPE; ++j) mul_binary_tile(j,HEAD_STRIPE+j,j);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(2,HEAD_STRIPE);
        for (uint32_t j=0; j<HEAD_STRIPE; ++j) pack_tile(j,2);
        tile_regs_release();
        cb_push_back(2,HEAD_STRIPE);
        cb_pop_front(0,HEAD_STRIPE);
        cb_pop_front(1,HEAD_STRIPE);
    }
#else
#ifdef MESSAGE_GATE
    constexpr uint32_t pages=4;
#else
    constexpr uint32_t pages=2;
#endif
    for(uint32_t i=0;i<count;++i) {
        cb_wait_front(0,pages);
        tile_regs_acquire();
        for(uint32_t j=0;j<pages;++j) copy_tile(0,j,j);
#ifdef MESSAGE_GATE
        tanh_tile_init(); tanh_tile(0); tanh_tile(1);
        mul_binary_tile_init(); mul_binary_tile(0,2,0); mul_binary_tile(1,3,1);
        sub_binary_tile_init(); sub_binary_tile(2,0,0);
        add_binary_tile_init(); add_binary_tile(0,1,0);
#else
        sigmoid_tile_init(); sigmoid_tile(1);
        mul_binary_tile_init(); mul_binary_tile(0,1,0);
#endif
#ifdef DECODE_RNE
        // Match TTNN typecast at BF16 midpoints before the packer narrows Dest.
        typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
        typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(0);
#endif
        tile_regs_commit(); tile_regs_wait();
        cb_reserve_back(2,1); pack_tile(0,2);
        tile_regs_release(); cb_push_back(2,1); cb_pop_front(0,pages);
    }
#endif
}
