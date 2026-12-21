// SPDX-License-Identifier: MIT
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"

inline void save(uint32_t cb, uint32_t count=1) {
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb,count);
    for(uint32_t t=0;t<count;++t) pack_tile(t,cb,t);
    tile_regs_release();
    cb_push_back(cb,count);
}

template <PoolType op, uint32_t cb, uint32_t tiles>
inline uint32_t reduce_row() {
    cb_wait_front(cb,tiles);
    tile_regs_acquire();
    for(uint32_t t=0;t<tiles;++t) copy_tile(cb,t,t);
    sfpu_reduce_init<op,DataFormat::Float32>();
    sfpu_reduce<op,DataFormat::Float32,ReduceDim::REDUCE_ROW>(0,tiles,1);
    sfpu_reduce<op,DataFormat::Float32,ReduceDim::REDUCE_COL>(0);
    if constexpr (op==PoolType::SUM) {
        recip_tile_init();
        recip_tile(0);
    }
    save(3);
    cb_wait_front(3,1);
    const uint32_t bits=read_tile_value(3,0,0);
    cb_pop_front(3,1);
    return bits;
}

void kernel_main() {
    constexpr uint32_t tiles=get_compile_time_arg_val(0);
    const uint32_t count=get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0,5);
    copy_init(0);
    for(uint32_t job=0;job<count;++job) {
        cb_wait_front(0,tiles); cb_wait_front(1,tiles);
        for(uint32_t t=0;t<tiles;++t) {
            tile_regs_acquire();
            copy_tile(0,t,0); copy_tile(1,t,1);
            add_binary_tile_init(); add_binary_tile(0,1,0);
            save(2);
        }
        cb_pop_front(0,tiles); cb_pop_front(1,tiles);
        const uint32_t negative_max=reduce_row<PoolType::MAX,2,tiles>()^0x80000000u;
        for(uint32_t t=0;t<tiles;++t) {
            tile_regs_acquire(); copy_tile(2,t,0);
            binop_with_scalar_tile_init(); add_unary_tile(0,negative_max);
            exp_tile_init<false>(); exp_tile<false>(0);
            save(4);
        }
        cb_pop_front(2,tiles);
        const uint32_t scale=reduce_row<PoolType::SUM,4,tiles>();
        tile_regs_acquire();
        for(uint32_t t=0;t<tiles;++t) {
            copy_tile(4,t,t);
            binop_with_scalar_tile_init(); mul_unary_tile(t,scale);
        }
        save(5,tiles); cb_pop_front(4,tiles);
    }
}
