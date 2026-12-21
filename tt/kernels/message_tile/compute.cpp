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

#if INK_SWEEP && defined(TRISC_MATH)
#include "blend.hpp"
#endif

void kernel_main() {
    constexpr uint32_t strip = get_compile_time_arg_val(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 2);
    cb_wait_front(1, 4*strip);
    for (uint32_t row = get_arg_val<uint32_t>(1); row < get_arg_val<uint32_t>(2); ++row) {
        cb_wait_front(0, 2);
        cb_wait_front(3, 2*strip);
        cb_reserve_back(2, strip);
        for (uint32_t j = 0; j < strip; ++j) {
            reconfig_data_format<SrcOrder::Reverse>(0, 1);
            matmul_block_init(0, 1, 0, 2, 1, 1);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 2; ++k)
                matmul_block(0, 1, k, 4*j + 2*k, 0, 0, 2, 1, 1);
#ifndef GATE_DIRECT
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(4, 2);
            pack_tile(0, 4);
            pack_tile(1, 4);
            tile_regs_release();
            cb_push_back(4, 2);
            cb_wait_front(4, 2);
            tile_regs_acquire();
            reconfig_data_format_srca(4);
            copy_init(4);
            copy_tile(4, 0, 0);
            copy_tile(4, 1, 1);
#else
            reconfig_data_format_srca(3);
            copy_init(3);
#endif
            copy_tile(3, 2*j, 2);
            copy_tile(3, 2*j+1, 3);
            tanh_tile_init();
#if INK_SWEEP
            MATH((_llk_math_eltwise_unary_sfpu_params_(blend_strip, 0, VectorMode::RC_custom)));
#else
            tanh_tile(0);
            tanh_tile(1);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            mul_binary_tile(1, 3, 1);
            sub_binary_tile_init();
            sub_binary_tile(2, 0, 0);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
#endif
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, 2);
            tile_regs_release();
#ifndef GATE_DIRECT
            cb_pop_front(4, 2);
#endif
        }
        cb_push_back(2, strip);
        cb_pop_front(0, 2);
        cb_pop_front(3, 2*strip);
    }
    cb_pop_front(1, 4*strip);
}
