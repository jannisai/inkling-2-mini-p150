// SPDX-License-Identifier: MIT
// A panel is one 32-token tile row, split into three equal 768-channel
// stripes. Each channel stripe fits one BF16 tile per selected expert.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t tokens=get_compile_time_arg_val(0), chunk=get_compile_time_arg_val(1);
    constexpr auto xa=TensorAccessorArgs<2>();
    constexpr auto da=TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ga=TensorAccessorArgs<da.next_compile_time_args_offset()>();
    const auto x=TensorAccessor(xa,get_arg_val<uint32_t>(0),INK_RAW_PAGES ? 2048 : 4608);
#ifdef INK_STRIPE_ROWS
    constexpr auto fa=TensorAccessorArgs<ga.next_compile_time_args_offset()>();
    const auto fast=TensorAccessor(fa,get_arg_val<uint32_t>(5),4608);
#endif
    const auto dest=TensorAccessor(da,get_arg_val<uint32_t>(1),256);
    const auto gain=TensorAccessor(ga,get_arg_val<uint32_t>(2),tokens*4);
    const uint32_t first=get_arg_val<uint32_t>(3),end=get_arg_val<uint32_t>(4);
    const uint32_t plan=get_write_ptr(3),scales=get_write_ptr(4);
    const auto* rows=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan);
    const auto* weights=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scales);
    // Only columns [0,768) are consumed, but the padded lanes must be finite.
    for (uint32_t i=0;i<16*chunk;++i)
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE),get_write_ptr(0)+2048*i+1536,512);
    for (uint32_t job=first;job<end;++job) {
        const uint32_t block=job/3,offset=(job%3)*1536;
        if (job==first || job%3==0) {
            for(uint32_t i=0;i<4;++i)
                noc_async_read(dest.get_noc_addr(4*block+i),plan+256*i,256);
            for(uint32_t k=0;k<8;++k)
                noc_async_read(gain.get_noc_addr(k,128*block),scales+128*k,128);
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        for(uint32_t i=0;i<32;i+=chunk) {
            cb_reserve_back(0,8*chunk);
            cb_reserve_back(1,1);
            const uint32_t buf=get_write_ptr(0);
            auto* out=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(1));
            for(uint32_t j=0;j<chunk;++j) {
                for(uint32_t k=0;k<8;++k) {
                    const uint32_t slot=j*8+k, row=rows[i*8+slot], local=buf+slot*2048;
#if INK_RAW_PAGES
                    const uint32_t pos=row*4608+offset,off=pos%2048;
                    const uint32_t split=2048-off<1536 ? 2048-off : 1536;
                    noc_async_read(x.get_noc_addr(pos/2048,off),local,split);
                    if (split<1536)
                        noc_async_read(x.get_noc_addr(pos/2048+1),local+split,1536-split);
#else
#ifdef INK_STRIPE_ROWS
                    const uint32_t idx=row/INK_STRIPE_ROWS;
#ifdef INK_DOWN_SPAN
                    uint64_t address;
                    if (row%INK_STRIPE_ROWS==0) {
                        address = fast.get_noc_addr(idx,offset);
                    } else {
                        const uint32_t flat = row-idx-1;
                        const uint32_t index = flat / INK_DOWN_SPAN;
                        const auto part = TensorAccessor(xa,get_arg_val<uint32_t>(index ? index+5 : 0),4608);
                        address = part.get_noc_addr(flat - index*INK_DOWN_SPAN,offset);
                    }
#else
                    const uint64_t address=(row%INK_STRIPE_ROWS==0) ?
                        fast.get_noc_addr(idx,offset) : x.get_noc_addr(row-idx-1,offset);
#endif
                    noc_async_read(address,local,1536);
#else
                    noc_async_read(x.get_noc_addr(row,offset),local,1536);
#endif
#endif
                    out[slot]=weights[k*32+i+j];
                }
            }
            noc_async_read_barrier();
            cb_push_back(0,8*chunk);
            cb_push_back(1,1);
        }
    }
}
