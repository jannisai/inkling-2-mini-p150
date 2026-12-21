// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t tokens = get_compile_time_arg_val(0);
    constexpr auto src_args = TensorAccessorArgs<1>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto dest = TensorAccessor(src_args, get_arg_val<uint32_t>(0), 256);
    const auto inverse = TensorAccessor(dst_args, get_arg_val<uint32_t>(1), 128);
    const uint32_t first = get_arg_val<uint32_t>(2), stop = get_arg_val<uint32_t>(3);
    const uint32_t input = get_write_ptr(0), output = get_write_ptr(1);
    const uint32_t count = (stop-first)*32;
    auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(output);
    for (uint32_t i=0;i<tokens/8;++i) noc_async_read(dest.get_noc_addr(i),input+i*256,256);
    for (uint32_t i=0;i<count;++i) src[i]=tokens;
    noc_async_read_barrier(); invalidate_l1_cache();
    const auto* positions = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(input);
    for (uint32_t i=0;i<tokens*8;++i) {
        const uint32_t row = positions[i]-first*32;
        if (row<count) src[row]=i/8;
    }
    for (uint32_t g=first;g<stop;++g) noc_async_write(output+(g-first)*128,inverse.get_noc_addr(g),128);
    noc_async_write_barrier();
}
