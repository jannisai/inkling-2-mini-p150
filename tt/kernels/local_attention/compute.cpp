// SPDX-License-Identifier: MIT
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

// Allocate intermediate buffers by the maximum tile count, so indexed loads
// never need to wrap a ring when the query position changes.
template<uint32_t cb>
inline void put_at(uint32_t slot) {
    tile_regs_commit(); tile_regs_wait(); pack_tile<true>(0,cb,slot); tile_regs_release();
}

inline void spread(uint32_t address) {
    volatile uint32_t* p=reinterpret_cast<volatile uint32_t*>(address);
    for(uint32_t r=0;r<32;++r) {
        const uint32_t idx=(r/16)*512+(r%16)*16, value=p[idx];
        for(uint32_t j=0;j<16;++j) {p[idx+j]=value; p[idx+256+j]=value;}
    }
}

template<bool maximum,uint32_t src>
inline void statistic(uint32_t count) {
    tile_regs_acquire();
    copy_tile(src,0,0);
    for(uint32_t i=1;i<count;++i) {
        copy_tile(src,i,1);
        if constexpr(maximum) { binary_max_tile_init(); binary_max_tile(0,1,0); }
        else {add_binary_tile_init(); add_binary_tile(0,1,0);}
    }
    if constexpr(maximum) {
        sfpu_reduce_init<PoolType::MAX,DataFormat::Float32>();
        sfpu_reduce<PoolType::MAX,DataFormat::Float32,ReduceDim::REDUCE_ROW>(0);
    } else {
        sfpu_reduce_init<PoolType::SUM,DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW>(0);
        recip_tile_init(); recip_tile(0);
    }
    cb_reserve_back(3,1); put_at<3>(0); cb_push_back(3,1); cb_wait_front(3,1);
    const uint32_t addr=get_tile_address(3,0);
    UNPACK((spread(addr)));
    (void)addr;
}

void kernel_main() {
    constexpr uint32_t qt=get_compile_time_arg_val(0),heads=get_compile_time_arg_val(1);
    constexpr uint32_t window=get_compile_time_arg_val(2),scale=get_compile_time_arg_val(3);
    constexpr uint32_t max_keys=window && window/32+1<qt ? window/32+1 : qt;
    constexpr uint32_t capacity=max_keys+1;
    const uint32_t first=get_arg_val<uint32_t>(0),step=get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,4);
#ifdef SHARE_KEYS
    for(uint32_t index=0;;++index) {
        const uint32_t job=(first+index/3*step)*3+index%3;
        if(job>=qt*heads) break;
#else
    for(uint32_t job=first;job<qt*heads;job+=step) {
#endif
        const uint32_t tile=job/heads,low=window && tile*32+1>window ? (tile*32+1-window)/32 : 0;
        const uint32_t nk=tile-low+1;
#ifdef LOCAL_RELATIVE
        constexpr uint32_t distances=get_compile_time_arg_val(4);
        cb_wait_front(12,distances); cb_wait_front(11,1); cb_reserve_back(9,distances);
        matmul_init(11,12);
        for(uint32_t d=0;d<distances;++d) {
            tile_regs_acquire(); matmul_tiles(11,12,0,d,0); put_at<9>(d);
        }
        cb_push_back(9,distances); cb_pop_front(11,1);
#endif
#ifdef KEY_BLOCK
        matmul_block_init(0,1,0,KEY_BLOCK,1,1);
        cb_wait_front(0,4); cb_reserve_back(4,capacity);
        for(uint32_t i=0;i<nk;i+=KEY_BLOCK) {
            cb_wait_front(1,4*KEY_BLOCK);
            tile_regs_acquire();
            for(uint32_t d=0;d<4;++d)
                matmul_block(0,1,d,d*KEY_BLOCK,0,0,KEY_BLOCK,1,1);
            tile_regs_commit(); tile_regs_wait();
            for(uint32_t j=0;j<KEY_BLOCK && i+j<nk;++j) pack_tile<true>(j,4,i+j);
            tile_regs_release(); cb_pop_front(1,4*KEY_BLOCK);
        }
#else
        matmul_init(0,1);
        cb_wait_front(0,4);
        cb_reserve_back(4,capacity);
#ifdef SHARE_KEYS
        cb_wait_front(1,max_keys*4);
        for(uint32_t i=0;i<nk;++i) {
            tile_regs_acquire();
            for(uint32_t d=0;d<4;++d) matmul_tiles(0,1,d,i*4+d,0);
            put_at<4>(i);
        }
        if(job%3==2) cb_pop_front(1,max_keys*4);
#else
        for(uint32_t i=0;i<nk;++i) {
            cb_wait_front(1,4); tile_regs_acquire();
            for(uint32_t d=0;d<4;++d) matmul_tiles(0,1,d,d,0);
            put_at<4>(i); cb_pop_front(1,4);
        }
#endif
#endif
        cb_push_back(4,capacity); cb_pop_front(0,4);
        cb_wait_front(4,capacity); cb_reserve_back(5,capacity);
        copy_init(4);
        for(uint32_t i=0;i<=nk;++i) {
            cb_wait_front(2,1); tile_regs_acquire();
            if(i<nk) {
                copy_tile(4,i,0); copy_tile(2,0,1);
                binop_with_scalar_tile_init(); mul_unary_tile(0,scale);
                add_binary_tile_init(); add_binary_tile(0,1,0);
            } else {copy_tile(2,0,0);}
            put_at<5>(i); cb_pop_front(2,1);
        }
        cb_pop_front(4,capacity); cb_push_back(5,capacity); cb_wait_front(5,capacity);
        statistic<true,5>(nk+1);
        cb_reserve_back(6,capacity);
        for(uint32_t i=0;i<=nk;++i) {
            tile_regs_acquire(); copy_tile(5,i,0); copy_tile(3,0,1);
            sub_binary_tile_init(); sub_binary_tile(0,1,0);
            exp_tile_init<false>(); exp_tile<false>(0);
            put_at<6>(i);
        }
        cb_pop_front(3,1); cb_pop_front(5,capacity); cb_push_back(6,capacity); cb_wait_front(6,capacity);
        statistic<false,6>(nk+1);
        cb_reserve_back(4,capacity);
        for(uint32_t i=0;i<nk;++i) {
            tile_regs_acquire(); copy_tile(6,i,0); copy_tile(3,0,1);
            mul_binary_tile_init(); mul_binary_tile(0,1,0);
            put_at<4>(i);
        }
        cb_pop_front(3,1); cb_pop_front(6,capacity); cb_push_back(4,capacity); cb_wait_front(4,capacity);
        matmul_block_init(4,7,0,4,1,1);
        tile_regs_acquire();
        for(uint32_t i=0;i<nk;++i) {
            cb_wait_front(7,4);
            matmul_block(4,7,i,0,0,0,4,1,1);
            cb_pop_front(7,4);
        }
        tile_regs_commit(); tile_regs_wait(); cb_reserve_back(8,4);
        for(uint32_t d=0;d<4;++d) pack_tile(d,8);
        tile_regs_release(); cb_push_back(8,4); cb_pop_front(4,capacity);
    }
}
