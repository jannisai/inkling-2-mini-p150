// SPDX-License-Identifier: MIT
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#ifdef FUSED_SWIGLU
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#endif
void kernel_main() {
    constexpr uint32_t kt = get_compile_time_arg_val(0), strip = get_compile_time_arg_val(1);

    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,2);
    constexpr uint32_t group=get_compile_time_arg_val(2);
    cb_wait_front(4,1); const uint32_t count=read_tile_value(4,0,0); cb_pop_front(4,1);
    matmul_block_init(0,1,0,group,1,1);
    for(uint32_t i=0;i<count;++i) {
        cb_wait_front(0,kt); cb_wait_front(1,kt*strip); cb_reserve_back(2,strip);
        for(uint32_t start=0;start<strip;start+=group) {
            tile_regs_acquire();
            for(uint32_t k=0;k<kt;++k)
                matmul_block(0,1,k,k*strip+start,0,0,group,1,1);
            tile_regs_commit(); tile_regs_wait();
            for(uint32_t j=0;j<group;++j) pack_tile(j,2);
            tile_regs_release();
        }
        cb_push_back(2,strip); cb_pop_front(0,kt); cb_pop_front(1,kt*strip);
    }
}
