// SPDX-License-Identifier: MIT
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#ifdef INK_SUM_COMMON
#include "../worker_range.hpp"
#endif

void kernel_main() {
    constexpr uint32_t tiles=get_compile_time_arg_val(0);
#ifdef INK_SUM_COMMON
    const auto range = InkWorkerRange::current();
    const uint32_t jobs = range.stop - range.first;
#else
    const uint32_t jobs=get_arg_val<uint32_t>(0);
#endif
    compute_kernel_hw_startup(0,2); copy_init(0);
    for(uint32_t job=0;job<jobs;++job) {
        cb_wait_front(0,8*tiles); cb_wait_front(1,1);
        tile_regs_acquire();
        for(uint32_t k=0;k<8;++k) {
            const uint32_t bits=read_tile_value(1,0,k);
            for(uint32_t t=0;t<tiles;++t) {
                const uint32_t dst=k==0?t:tiles;
                copy_tile(0,k*tiles+t,dst);
                binop_with_scalar_tile_init(); mul_unary_tile(dst,bits);
                if(k!=0) {add_binary_tile_init(); add_binary_tile(t,dst,t);}
            }
        }
        tile_regs_commit(); tile_regs_wait(); cb_reserve_back(2,tiles);
        for(uint32_t t=0;t<tiles;++t) pack_tile(t,2);
        tile_regs_release(); cb_push_back(2,tiles);
        cb_pop_front(0,8*tiles); cb_pop_front(1,1);
    }
}
