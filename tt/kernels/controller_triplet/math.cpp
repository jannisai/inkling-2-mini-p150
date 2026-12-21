// SPDX-License-Identifier: MIT
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"

// Define SLOT_SUM: a leader adds its 36 partial rows from 256-byte blocks of three receive tiles with two SFPU
// loads each, in the same order as the 35 whole-tile additions it replaces: the sums are the same bits. The
// result lies in block 0 of the packed tile. See rowproj/compute.cpp (ROWPROJ_SLOT_SUM) and write.cpp.
#if defined(SLOT_SUM) && defined(TRISC_MATH)
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

inline void add_blocks() {
    sfpi::vFloat even = sfpi::dst_reg[0], odd = sfpi::dst_reg[1];
#pragma GCC unroll 64
    for (int j = 1; j < 36; ++j) {
        even = even + sfpi::vFloat(sfpi::dst_reg[2 * j]);
        odd = odd + sfpi::vFloat(sfpi::dst_reg[2 * j + 1]);
    }
    sfpi::dst_reg[0] = even;
    sfpi::dst_reg[1] = odd;
}
#endif

void emit() {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(2);
    pack_tile(0,2);
    tile_regs_release();
    cb_push_back(2,1);
}

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,2);
    cb_wait_front(0,8);
    cb_wait_front(1,8);
    reconfig_data_format<SrcOrder::Reverse>(0,1);
    matmul_block_init(0,1,0,1,1,1);
    for (uint32_t chunk=0;chunk<2;++chunk) {
        cb_reserve_back(2,1);
        tile_regs_acquire();
        for (uint32_t k=4*chunk;k<4*chunk+4;++k)
            matmul_block(0,1,k,k,0,0,1,1,1);
        emit();
    }
    cb_pop_front(0,8);
    cb_pop_front(1,8);
    if (get_arg_val<uint32_t>(0)!=0) return;
#ifdef SLOT_SUM
    cb_wait_front(3,3);
    cb_reserve_back(2,1);
    tile_regs_acquire();
    reconfig_data_format_srca(3);
    copy_init(3);
    for (uint32_t t=0;t<3;++t) copy_tile(3,t,t);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(add_blocks, 0, VectorMode::RC_custom)));
    emit();
    cb_pop_front(3,3);
#else
    cb_wait_front(3,36);
    cb_reserve_back(2,1);
    tile_regs_acquire();
    reconfig_data_format_srca(3);
    copy_init(3);
    copy_tile(3,0,0);
    for (uint32_t j=1;j<36;++j) {
        reconfig_data_format_srca(3);
        copy_init(3);
        copy_tile(3,j,1);
        add_binary_tile_init();
        add_binary_tile(0,1,0);
    }
    emit();
    cb_pop_front(3,36);
#endif
}
