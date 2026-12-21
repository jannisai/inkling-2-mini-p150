// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main(){
    constexpr uint32_t strip=get_compile_time_arg_val(0),cols=get_compile_time_arg_val(1);
    constexpr auto xa=TensorAccessorArgs<2>();constexpr auto wa=TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    const auto x=TensorAccessor(xa,get_arg_val<uint32_t>(0),4096);const uint32_t wsize=get_tile_size(1);
    const auto w=TensorAccessor(wa,get_arg_val<uint32_t>(1),wsize);
    const uint32_t col=get_arg_val<uint32_t>(4);
    const uint32_t xp=get_write_ptr(0);
    auto* zero=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xp);
    constexpr uint32_t stride=16/INK_FOLD+INK_LIFT_BIAS;
#if INK_LIFT_DMA
    // All sparse rows keep their holes, even when a different graph used
    // this SRAM immediately before us. Clear both buffers before the first
    // scatter and install the optional bias only after the clear completes.
    constexpr uint32_t total = 2 * stride * 4096;
    for (uint32_t i = 0; i < total; i += MEM_ZEROS_SIZE) {
        const uint32_t left = total - i;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), xp + i,
                       left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
#else
    for(uint32_t i=0;i<2*stride*1024;++i)zero[i]=0;
#endif
    constexpr uint32_t per=32/INK_FOLD,kt=16/INK_FOLD;
    const uint32_t phase = get_arg_val<uint32_t>(6+2*INK_LIFT_TRIANGLE);
    cb_reserve_back(1,stride*strip);
    const uint32_t wp=get_write_ptr(1);
    for(uint32_t k=0;k<stride;++k) {
        const uint32_t row=(k==kt) ? 16 : phase*kt+k;
        for(uint32_t j=0;j<strip;++j)
            noc_async_read(w.get_noc_addr(row*cols+col+j),wp+(k*strip+j)*wsize,wsize);
    }
#if INK_LIFT_BIAS
    for(uint32_t b=0;b<2;++b)for(uint32_t r=0;r<32;++r) {
        const uint32_t c = phase*per + r%per;
        zero[(b*stride+stride-1)*1024 + (r/16)*512 + (r%16)*16 + (c/16)*256 + c%16] = 0x3f800000u;
    }
#endif
    noc_async_read_barrier();
    cb_push_back(1,stride*strip);
    for(uint32_t job=get_arg_val<uint32_t>(2);job<get_arg_val<uint32_t>(3);++job){
#if INK_LIFT_TRIANGLE
        const uint32_t skip=get_arg_val<uint32_t>(5),live=get_arg_val<uint32_t>(6);
        const uint32_t g=job+(job/live+1)*skip;
#else
        const uint32_t g=job;
#endif
        const uint32_t cache=get_write_ptr(4);
        const uint32_t row_offset=phase*per,source0=get_arg_val<uint32_t>(5+2*INK_LIFT_TRIANGLE)+g*INK_FOLD
            +(g*INK_FOLD/INK_LIFT_ROWS)*INK_LIFT_GAP;
        for (uint32_t f=0;f<INK_FOLD;++f) {
            if constexpr(INK_FOLD==1) {
                noc_async_read(x.get_noc_addr(source0),cache,4096);
            } else {
                const uint32_t off=(row_offset/16)*2048+(row_offset%16)*64;
                noc_async_read(x.get_noc_addr(source0+f,off),cache+f*per*64,per*64);
            }
        }
        cb_reserve_back(0,stride);
        const uint32_t target=get_write_ptr(0);
        noc_async_read_barrier();invalidate_l1_cache();
        const auto* source=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cache);
        {
#if INK_LIFT_DMA == 2
            // Every nonzero segment occupies exactly one aligned 64-byte
            // row of an FP32 face. Move it as a packet on the local NoC.
            noc_async_read_one_packet_set_state(get_noc_addr(cache),64);
#endif
            for(uint32_t i=0;i<32;++i){
                const uint32_t local=i%per;
                const uint32_t src=(INK_FOLD==1)?(i/16)*512+i%16*16:i*16;
                const uint32_t dst=(local/2)*1024+(i/16)*512+(i%16)*16+(local%2)*256;
#if INK_LIFT_DMA == 2
                noc_async_read_one_packet_with_state(cache+src*4,target+dst*4);
#else
                auto* dest=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(target);
                #pragma GCC unroll 16
                for(uint32_t c=0;c<16;++c)dest[dst+c]=source[src+c];
#endif
            }
#if INK_LIFT_DMA == 2
            noc_async_read_barrier();
#endif
            cb_push_back(0,stride);
        }
    }
}
