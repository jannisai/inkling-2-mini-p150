// SPDX-License-Identifier: MIT
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"

// Stock FP32 matmul forms two-K-tile dot products and adds them in the packer.
// Keep this granularity even when a reader delivers longer bank bursts.
void kernel_main() {
    constexpr uint32_t kt=get_compile_time_arg_val(0), columns=get_compile_time_arg_val(1);
    constexpr uint32_t burst=get_compile_time_arg_val(2);
    static_assert(burst%2==0 && kt%burst==0 && kt>2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,2);
    matmul_block_init(0,1,0,columns,1,2);
    cb_wait_front(0,kt);
    for (uint32_t start=0;start<kt;start+=burst) {
        cb_wait_front(1,burst*columns);
        for (uint32_t inner=0;inner<burst;inner+=2) {
            const uint32_t offset=start+inner;
            const bool final=offset+2==kt;
            tile_regs_acquire();
            if (final) {
                cb_wait_front(3,columns);
                copy_tile_to_dst_init_short_with_dt(1,3);
                for (uint32_t c=0;c<columns;++c) copy_tile(3,c,c);
                cb_pop_front(3,columns);
                reconfig_data_format_srca(3,1);
                matmul_block_init(0,1,0,columns,1,2);
            }
            matmul_block(0,1,offset,inner*columns,0,0,columns,1,2);
            matmul_block(0,1,offset+1,(inner+1)*columns,0,0,columns,1,2);
            tile_regs_commit();
            const uint32_t cb=final ? 2 : 3;
            cb_reserve_back(cb,columns);
            tile_regs_wait();
            PACK((llk_pack_reconfig_l1_acc(!final && offset!=0)));
            for (uint32_t c=0;c<columns;++c) pack_tile<true>(c,cb,c);
            tile_regs_release();
            cb_push_back(cb,columns);
            if (offset+4<kt) {
                cb_wait_front(3,columns);
                cb_pop_front(3,columns);
            }
        }
        cb_pop_front(1,burst*columns);
    }
    cb_pop_front(0,kt);
}
