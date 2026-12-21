// SPDX-License-Identifier: MIT
#include <cstdint>
#include "api/compute/matmul.h"
#ifdef BANK_QUERY_TILE
#include "api/compute/sfpu_binary_bcast.h"
#endif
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

void kernel_main(){
    constexpr uint32_t nq=get_compile_time_arg_val(0),span=get_compile_time_arg_val(1),shards=get_compile_time_arg_val(2);
    constexpr uint32_t scale=get_compile_time_arg_val(3);
    compute_kernel_hw_startup<SrcOrder::Reverse>(1,8,9);
    cb_wait_front(1,span);
    cb_wait_front(8,span);
    reconfig_data_format<SrcOrder::Reverse>(1,8);
    matmul_init(1,8);
    tile_regs_acquire();
    for(uint32_t j=0;j<span;++j)
        matmul_tiles(1,8,j,j,0);
    pack_reconfig_data_format(9);
    save(9);
    cb_pop_front(8,span);
    if(get_arg_val<uint32_t>(0)==0){
        cb_wait_front(10,shards);
        tile_regs_acquire();
        reconfig_data_format_srca(10);copy_init(10);copy_tile(10,0,0);
        for(uint32_t j=1;j<shards;++j){
            reconfig_data_format_srca(10);copy_init(10);copy_tile(10,j,1);
            add_binary_tile_init();add_binary_tile(0,1,0);
        }
        pack_reconfig_data_format(11);save(11);
        cb_pop_front(10,shards);
    }
#ifdef BANK_QUERY_TILE
    // Softmax each query independently. The serial kernel does the same
    // row reductions followed by a reduction over 31 fully masked rows.
    {
        (void)nq;
        cb_wait_front(0,1);
        reconfig_data_format_srca(0);
        copy_init(0);
        pack_reconfig_data_format(4);
        tile_regs_acquire();
        copy_tile(0,0,0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0,scale);
        save(4);
        cb_pop_front(0,1);
        cb_wait_front(4,1);
        tile_regs_acquire();
        copy_tile(4,0,0);
        copy_tile(4,0,1);
        sfpu_reduce_init<PoolType::MAX,DataFormat::Float32>();
        sfpu_reduce<PoolType::MAX,DataFormat::Float32,ReduceDim::REDUCE_ROW>(1);
        binop_with_scalar_tile_init();
        mul_unary_tile(1,0xbf800000u);
        sfpu_add_bcast_col_init();
        sfpu_add_bcast_col(0,1);
        exp_tile_init<false>(); exp_tile<false>(0);
        save(7);
        cb_pop_front(4,1);
        cb_wait_front(7,1);
        tile_regs_acquire();
        copy_tile(7,0,0);
        copy_tile(7,0,1);
        sfpu_reduce_init<PoolType::SUM,DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW>(1);
        recip_tile_init(); recip_tile(1);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0,1);
        save(5);
        cb_pop_front(7,1);
#else
    for(uint32_t q=0;q<nq;++q){
        cb_wait_front(0,1);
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
#endif
        cb_wait_front(5,1);
        reconfig_data_format<SrcOrder::Reverse>(5,1); pack_reconfig_data_format(2);
        matmul_init(5,1);
        cb_reserve_back(2,span);
        for(uint32_t j=0;j<span;++j){
            tile_regs_acquire();
            matmul_tiles(5,1,0,j,0);
            tile_regs_commit();tile_regs_wait();pack_tile(0,2,j);tile_regs_release();
        }
        cb_push_back(2,span);
        cb_pop_front(5,1);
    }
    cb_pop_front(1,span);
}
