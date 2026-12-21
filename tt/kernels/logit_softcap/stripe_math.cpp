// SPDX-License-Identifier: MIT
// Apply the normal softcap before comparing. Keep a winner for each lane
// in Dest throughout this worker's entire stripe of the vocabulary.
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace {
using sfpi::dst_reg;
using sfpi::vFloat;
using sfpi::vUInt;

inline void keep_first(uint32_t tile) {
    // Row-major tie order within a lane is tile order. Store the local index
    // in the low significand of a normal FP32 value for packing.
    const vFloat id = sfpi::as<vFloat>(vUInt(tile | 0x3f800000u));
#pragma GCC unroll 8
    for (int i = 0; i < 32; ++i) {
        vFloat value = dst_reg[i];
        vUInt absbits = sfpi::as<vUInt>(value) & 0x7fffffffu;
        v_if (absbits > 0x7f800000u) {
            value = sfpi::as<vFloat>(vUInt(0x7f7fffffu));
        }
        v_endif;
        v_if (value > vFloat(dst_reg[64+i])) {
            dst_reg[64+i] = value;
            dst_reg[96+i] = id;
        }
        v_endif;
    }
}
}
#endif

void kernel_main() {
    constexpr uint32_t cap = get_compile_time_arg_val(0);
    const uint32_t tiles = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0,2);
    copy_init(0);
    cb_reserve_back(2,2);
    tile_regs_acquire();
    fill_tile_init();
    fill_tile_bitcast(1,cap);
    fill_tile_bitcast(2,0xff7fffffu);
    fill_tile_bitcast(3,0x3f800000u);
    for (uint32_t j=0; j<tiles; ++j) {
        cb_wait_front(0,1);
        copy_tile(0,0,0);
        cb_pop_front(0,1);
        div_binary_tile_init();
        div_binary_tile(0,1,0);
        tanh_tile_init();
        tanh_tile(0);
        mul_binary_tile_init();
        mul_binary_tile(0,1,0);
        MATH((_llk_math_eltwise_unary_sfpu_params_(keep_first, 0, VectorMode::RC_custom, j)));
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(2,2);
    pack_tile(3,2);
    tile_regs_release();
    cb_push_back(2,2);
}
