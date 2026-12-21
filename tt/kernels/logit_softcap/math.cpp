// SPDX-License-Identifier: MIT
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"

#ifdef DRAFT_CORRECTION
#include "api/compute/reconfig_data_format.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "../draft_precision.hpp"
namespace {
using namespace sfpi;
inline void corrected_logits() {
    // Keep the cast following the FP32 projection+bias and the following
    // BF16 addition separate, just as in the sequence of stock operators.
    #pragma GCC unroll 4
    for (int i=0; i<32; ++i) {
        vFloat adjust = draft_precision::bf(vFloat(dst_reg[32+i]) + vFloat(dst_reg[64+i]));
        vFloat base = dst_reg[i];
        dst_reg[i] = draft_precision::bf_sum(base,adjust);
    }
}
}
#endif
#endif

void kernel_main() {
    constexpr uint32_t cap = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0,2);
    copy_init(0);
    for (uint32_t j = 0; j < get_arg_val<uint32_t>(0); ++j) {
        cb_wait_front(0,1);
        cb_reserve_back(2,1);
        tile_regs_acquire();
#ifdef DRAFT_CORRECTION
        reconfig_data_format_srca(0);
        copy_init(0);
#endif
        copy_tile(0,0,0);
#ifdef DRAFT_CORRECTION
        cb_wait_front(5,1);
        cb_wait_front(6,1);
        reconfig_data_format_srca(5);
        copy_init(5);
        copy_tile(5,0,1);
        copy_tile(6,0,2);
        cb_pop_front(5,1);
        cb_pop_front(6,1);
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused,DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(corrected_logits,0,VectorMode::RC_custom)));
#endif
        fill_tile_init();
        fill_tile_bitcast(1,cap);
        div_binary_tile_init();
        div_binary_tile(0,1,0);
        tanh_tile_init();
        tanh_tile(0);
        mul_binary_tile_init();
        mul_binary_tile(0,1,0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0,2);
        tile_regs_release();
        cb_push_back(2,1);
        cb_pop_front(0,1);
    }
}
