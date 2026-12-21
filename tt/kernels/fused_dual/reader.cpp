// SPDX-License-Identifier: MIT
// One worker owns a strip of output columns across consecutive packed row blocks.
// Keep the entire BFP8 strip in a single circular buffer, reusing its physical pages
// while the next block selects the same expert.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t kt = get_compile_time_arg_val(0), nt = get_compile_time_arg_val(1);
    constexpr uint32_t strip = get_compile_time_arg_val(2), wave = get_compile_time_arg_val(3);
    constexpr auto aa = TensorAccessorArgs<4>();
    constexpr auto wa = TensorAccessorArgs<aa.next_compile_time_args_offset()>();
    constexpr auto la = TensorAccessorArgs<wa.next_compile_time_args_offset()>();
    constexpr uint32_t half=kt/2;
#ifdef OUTPUT_SIDE
    constexpr uint32_t offset=half, weights_cb=5, metadata_cb=6;
    constexpr auto oa=TensorAccessorArgs<la.next_compile_time_args_offset()>();
    const uint32_t osize=get_tile_size(2);
    const auto out=TensorAccessor(oa,get_arg_val<uint32_t>(6),osize);
#else
    constexpr uint32_t offset=0, weights_cb=1, metadata_cb=3;
#endif
    const uint32_t asize = get_tile_size(0), wsize = get_tile_size(1);
    const auto a = TensorAccessor(aa,get_arg_val<uint32_t>(0),asize);
    const auto w = TensorAccessor(wa,get_arg_val<uint32_t>(1),wsize);
    const auto labels = TensorAccessor(la,get_arg_val<uint32_t>(2),wave*2);
    const uint32_t first = get_arg_val<uint32_t>(3), end = get_arg_val<uint32_t>(4);
    const uint32_t column = get_arg_val<uint32_t>(5);
    const uint32_t meta = get_write_ptr(metadata_cb);
    auto* expert = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(meta);
    uint32_t last_wave = 0xffffffffu, last_expert = 0xffffffffu;
    for (uint32_t group=first; group<end; ++group) {
        if (group/wave != last_wave) {
            noc_async_read(labels.get_noc_addr(group/wave),meta,wave*2);
            noc_async_read_barrier();
            invalidate_l1_cache();
            last_wave = group/wave;
        }
        const uint32_t e = expert[group%wave];
#ifndef OUTPUT_SIDE
        cb_reserve_back(0,kt);
        const uint32_t act = get_write_ptr(0);
        for (uint32_t k=0;k<kt;++k)
            noc_async_read(a.get_noc_addr(group*kt+k),act+k*asize,asize);
#endif
        cb_reserve_back(weights_cb,half*strip);
        if (e != last_expert) {
            const uint32_t weight = get_write_ptr(weights_cb);
            for (uint32_t k=offset;k<offset+half;++k) {
                for (uint32_t j=0;j<strip;++j) {
#ifdef FUSED_SWIGLU
                    const uint32_t tile=(e*kt+k)*nt+column+j%(strip/2)+(j/(strip/2))*(nt/2);
#else
                    const uint32_t tile = (e*kt+k)*nt+column+j;
#endif
#ifdef BURST_WEIGHT
                    const uint32_t c=tile%nt;
                    const uint32_t page=e*kt*nt+(c/24*kt+k)*24+c%24;
#else
                    const uint32_t page=tile;
#endif
                    noc_async_read(w.get_noc_addr(page),weight+((k-offset)*strip+j)*wsize,wsize);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(weights_cb,half*strip);
#ifndef OUTPUT_SIDE
        cb_push_back(0,kt);
#else
#ifdef FUSED_SWIGLU
        constexpr uint32_t width=strip/2, cols=nt/2;
#else
        constexpr uint32_t width=strip, cols=nt;
#endif
        cb_wait_front(2,width);
        for(uint32_t j=0;j<width;++j)
            noc_async_write(get_read_ptr(2)+j*osize,out.get_noc_addr(group*cols+column+j),osize);
        noc_async_write_barrier(); cb_pop_front(2,width);
#endif
        last_expert = e;
    }
}
