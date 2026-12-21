// SPDX-License-Identifier: MIT
// Gather the eight long expert rows directly into SRAM for a single token.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t tokens=get_compile_time_arg_val(0),width=get_compile_time_arg_val(1);
    constexpr uint32_t tiles=(width+1023)/1024,bytes=width*2,stride=tiles*2048;
    constexpr auto xa=TensorAccessorArgs<2>();
    constexpr auto da=TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ga=TensorAccessorArgs<da.next_compile_time_args_offset()>();
    const auto x=TensorAccessor(xa,get_arg_val<uint32_t>(0),INK_RAW_PAGES?2048:bytes);
    const auto dest=TensorAccessor(da,get_arg_val<uint32_t>(1),256);
    const auto gain=TensorAccessor(ga,get_arg_val<uint32_t>(2),tokens*4);
    const uint32_t first=get_arg_val<uint32_t>(3),end=get_arg_val<uint32_t>(4);
    const uint32_t plan=get_write_ptr(3),scales=get_write_ptr(4);
    const auto* rows=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan);
    const auto* weights=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scales);
    bool init=true;
    for(uint32_t t=first;t<end;++t) {
        if(t==first || t%8==0) noc_async_read(dest.get_noc_addr(t/8),plan,256);
        if(t==first || t%32==0)
            for(uint32_t k=0;k<8;++k) noc_async_read(gain.get_noc_addr(k,(t/32)*128),scales+k*128,128);
        noc_async_read_barrier(); invalidate_l1_cache();
        cb_reserve_back(0,8*tiles); cb_reserve_back(1,1);
        const uint32_t buf=get_write_ptr(0);
        auto* out=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(1));
        for(uint32_t k=0;k<8;++k) {
#if INK_RAW_PAGES
            uint32_t pos=rows[(t%8)*8+k]*bytes,done=0;
            while(done<bytes){
                const uint32_t off=pos%2048;
                const uint32_t n=bytes-done < 2048-off ? bytes-done : 2048-off;
                noc_async_read(x.get_noc_addr(pos/2048,off),buf+k*stride+done,n);
                done+=n;pos+=n;
            }
#else
            noc_async_read(x.get_noc_addr(rows[(t%8)*8+k]),buf+k*stride,bytes);
#endif
            out[k]=weights[k*32+t%32];
            if(init) {
                auto* pad=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf+k*stride+bytes);
                for(uint32_t z=0;z<(stride-bytes)/4;++z) pad[z]=0;
            }
        }
        init=false; noc_async_read_barrier();
        cb_push_back(0,8*tiles); cb_push_back(1,1);
    }
}
