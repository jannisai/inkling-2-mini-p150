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
    const uint32_t asize = get_tile_size(0), wsize = get_tile_size(1);
    const auto a = TensorAccessor(aa,get_arg_val<uint32_t>(0),asize);
    const auto w = TensorAccessor(wa,get_arg_val<uint32_t>(1),wsize);
    const auto labels = TensorAccessor(la,get_arg_val<uint32_t>(2),wave*2);
    const uint32_t first = get_arg_val<uint32_t>(3), end = get_arg_val<uint32_t>(4);
    const uint32_t column = get_arg_val<uint32_t>(5);
    const uint32_t meta = get_write_ptr(3);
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
        cb_reserve_back(0,kt);
        const uint32_t act = get_write_ptr(0);
        for (uint32_t k=0;k<kt;++k)
            noc_async_read(a.get_noc_addr(group*kt+k),act+k*asize,asize);
        cb_reserve_back(1,kt*strip);
        if (e != last_expert) {
            const uint32_t weight = get_write_ptr(1);
            for (uint32_t k=0;k<kt;++k) {
                for (uint32_t j=0;j<strip;++j) {
                    const uint32_t tile = (e*kt+k)*nt+column+j;
                    noc_async_read(w.get_noc_addr(tile),weight+(k*strip+j)*wsize,wsize);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(0,kt);
        cb_push_back(1,kt*strip);
        last_expert = e;
    }
}
