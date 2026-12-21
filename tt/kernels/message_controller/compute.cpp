// SPDX-License-Identifier: MIT
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rdiv.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

inline void spread_column0(uint32_t tile_addr, uint32_t n_rows) {
    volatile uint32_t* const tile = reinterpret_cast<volatile uint32_t*>(tile_addr);
    for (uint32_t r = 0; r < n_rows; ++r) {
        volatile uint32_t* const left = tile + (2 * (r >> 4)) * 256 + (r & 15) * 16;
        const uint32_t v = left[0];
        for (uint32_t k = 1; k < 16; ++k) {
            left[k] = v;
        }
        for (uint32_t k = 0; k < 16; ++k) {
            left[256 + k] = v;
        }
    }
}

void kernel_main() {
    constexpr uint32_t cols=get_compile_time_arg_val(0), inverse=get_compile_time_arg_val(1), eps=get_compile_time_arg_val(2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(4,1,2);
    for(uint32_t job=0;job<get_arg_val<uint32_t>(0);++job) {
        cb_reserve_back(4,2*cols); copy_init(0);
        for(uint32_t s=0;s<2;++s) {
        pack_reconfig_data_format(3);
        cb_wait_front(0,cols);
        tile_regs_acquire();
        copy_tile(0,0,0);
        mul_binary_tile_init(); mul_binary_tile(0,0,0);
        for(uint32_t i=1;i<cols;++i) {
            copy_tile(0,i,1); mul_binary_tile_init(); mul_binary_tile(1,1,1);
            add_binary_tile_init(); add_binary_tile(0,1,0);
        }
        sfpu_reduce_init<PoolType::SUM,DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW>(0);
        binop_with_scalar_tile_init(); mul_unary_tile(0,inverse); add_unary_tile(0,eps);
        rsqrt_tile_init(); rsqrt_tile(0);
        tile_regs_commit(); tile_regs_wait(); cb_reserve_back(3,1); pack_tile(0,3);
        tile_regs_release(); cb_push_back(3,1); cb_wait_front(3,1);
        const uint32_t addr=get_tile_address(3,0);
        UNPACK((spread_column0(addr,32)));
        (void)addr;
        pack_reconfig_data_format(4);
        for(uint32_t i=0;i<cols;++i) {
            tile_regs_acquire(); copy_tile(0,i,0); copy_tile(3,0,1);
            mul_binary_tile_init(); mul_binary_tile(0,1,0);

            tile_regs_commit(); tile_regs_wait();
            pack_tile<true>(0,4,s*cols+i); tile_regs_release();
        }
            cb_pop_front(0,cols); cb_pop_front(3,1);
        }
        cb_push_back(4,2*cols); cb_wait_front(4,2*cols); matmul_init(4,1);
        tile_regs_acquire();
        for(uint32_t base=0;base<2*cols;base+=8) {
            cb_wait_front(1,8);
            for(uint32_t j=0;j<8;++j) matmul_tiles(4,1,base+j,j,0);
            cb_pop_front(1,8);
        }
        tile_regs_commit(); tile_regs_wait(); cb_reserve_back(2,1); pack_reconfig_data_format(2);
        pack_tile(0,2); tile_regs_release(); cb_push_back(2,1); cb_pop_front(4,2*cols);
    }
}
