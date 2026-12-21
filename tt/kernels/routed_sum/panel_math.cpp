// SPDX-License-Identifier: MIT
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t chunk=get_compile_time_arg_val(0);
    const uint32_t count=get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0,2);
    for(uint32_t job=0;job<count;++job) {
        copy_init(0);
        cb_reserve_back(5,32);
        for(uint32_t i=0;i<32;i+=chunk) {
            cb_wait_front(0,8*chunk);
            cb_wait_front(1,1);
            for(uint32_t j=0;j<chunk;++j) {
                tile_regs_acquire();
                for(uint32_t k=0;k<8;++k) {
                    const uint32_t idx=j*8+k;
                    const uint32_t dst=k!=0;
                    copy_tile(0,idx,dst);
                    const uint32_t bits=read_tile_value(1,0,idx);
                    binop_with_scalar_tile_init(); mul_unary_tile(dst,bits);
                    if(k) {add_binary_tile_init(); add_binary_tile(0,1,0);}
                }
                tile_regs_commit(); tile_regs_wait();
                pack_tile(0,5);
                tile_regs_release();
            }
            cb_pop_front(0,8*chunk);
            cb_pop_front(1,1);
        }
        cb_push_back(5,32);
        compute_kernel_lib::tilize<32,5,2>(1);
    }
}
