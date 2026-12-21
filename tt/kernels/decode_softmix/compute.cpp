// SPDX-License-Identifier: MIT
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"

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
    constexpr uint32_t scale=get_compile_time_arg_val(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(5,1,2);
    for(uint32_t job=0;job<get_arg_val<uint32_t>(0);++job) {
        cb_wait_front(0,1); cb_wait_front(1,1);
        reconfig_data_format_srca(0); copy_init(0); pack_reconfig_data_format(4);
        tile_regs_acquire(); copy_tile(0,0,0);
        binop_with_scalar_tile_init(); mul_unary_tile(0,scale); save(4); cb_pop_front(0,1);
        const uint32_t negmax=reduce_row<PoolType::MAX,4,1>()^0x80000000u;
        tile_regs_acquire(); copy_tile(4,0,0);
        binop_with_scalar_tile_init(); add_unary_tile(0,negmax);
        exp_tile_init<false>(); exp_tile<false>(0); save(7); cb_pop_front(4,1);
        const uint32_t inv=reduce_row<PoolType::SUM,7,1>();
        tile_regs_acquire(); copy_tile(7,0,0);
        binop_with_scalar_tile_init(); mul_unary_tile(0,inv); save(5); cb_pop_front(7,1);
        cb_wait_front(5,1);
        reconfig_data_format<SrcOrder::Reverse>(5,1); pack_reconfig_data_format(2);
        matmul_init(5,1); tile_regs_acquire(); matmul_tiles(5,1,0,0,0);
        save(2); cb_pop_front(5,1); cb_pop_front(1,1);
    }
}
