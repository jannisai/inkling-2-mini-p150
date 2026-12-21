// SPDX-License-Identifier: MIT
// Eight diagonal gain tiles multiply the eight BF16 expert-output tiles for 32 tokens.
// A diagonal entry scales precisely one token row. The other entries stay zero.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t tokens=get_compile_time_arg_val(0), nt=get_compile_time_arg_val(1);
    constexpr uint32_t strip=get_compile_time_arg_val(2);
    constexpr auto ya=TensorAccessorArgs<3>();
    constexpr auto ga=TensorAccessorArgs<ya.next_compile_time_args_offset()>();
    const auto y=TensorAccessor(ya,get_arg_val<uint32_t>(0),2048);
    const auto gain=TensorAccessor(ga,get_arg_val<uint32_t>(1),tokens*4);
    const uint32_t begin=get_arg_val<uint32_t>(2),end=get_arg_val<uint32_t>(3);
    const uint32_t scratch=get_write_ptr(3);
    const auto* weights=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    bool first=true;
    for (uint32_t job=begin;job<end;++job) {
        const uint32_t tile_row=job/(nt/strip), col=(job%(nt/strip))*strip;
        cb_reserve_back(0,8);
        cb_reserve_back(1,8*strip);
        const uint32_t values=get_write_ptr(1);
        for (uint32_t k=0;k<8;++k) {
            noc_async_read(gain.get_noc_addr(k,tile_row*128),scratch+k*128,128);
            for (uint32_t j=0;j<strip;++j)
                noc_async_read(y.get_noc_addr((k*(tokens/32)+tile_row)*nt+col+j),values+(k*strip+j)*2048,2048);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        auto* diag=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(0));
        if (first) {
            for (uint32_t i=0;i<8*1024;++i) diag[i]=0;
            first=false;
        }
        for (uint32_t k=0;k<8;++k) {
            for (uint32_t r=0;r<32;++r) {
                const uint32_t offset=(r>=16?768:0)+(r%16)*17;
                diag[k*1024+offset]=weights[k*32+r];
            }
        }
        cb_push_back(0,8);
        cb_push_back(1,8*strip);
    }
}
