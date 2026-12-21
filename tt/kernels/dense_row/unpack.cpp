// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t kt = get_compile_time_arg_val(0), nt = get_compile_time_arg_val(1);
    constexpr uint32_t strip = get_compile_time_arg_val(2), banks = get_compile_time_arg_val(3);
    constexpr auto src_args = TensorAccessorArgs<4>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args,get_arg_val<uint32_t>(0),2048);
    const auto dst = TensorAccessor(dst_args,get_arg_val<uint32_t>(1),2048);
    const uint32_t end = get_arg_val<uint32_t>(3), scratch = get_write_ptr(0);
    for (uint32_t start=get_arg_val<uint32_t>(2); start<end; start+=8) {
        const uint32_t count = end-start<8 ? end-start : 8;
        for (uint32_t i=0; i<count; ++i) {
            const uint32_t k = (start+i)/nt, col = (start+i)%nt;
            const uint32_t g = col/(strip*banks), j = (col/banks)%strip;
            const uint32_t tile = (((g*kt+k)*strip+j)*banks) + col%banks;
            noc_async_read(src.get_noc_addr(tile),scratch+i*2048,2048);
        }
        noc_async_read_barrier();
        for (uint32_t i=0; i<count; ++i)
            noc_async_write(scratch+i*2048,dst.get_noc_addr(start+i),2048);
        noc_async_write_barrier();
    }
}
