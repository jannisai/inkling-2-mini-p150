// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t kt=get_compile_time_arg_val(0),nt=get_compile_time_arg_val(1);
    constexpr bool inverse=get_compile_time_arg_val(2);
    constexpr auto ia=TensorAccessorArgs<3>();
    constexpr auto oa=TensorAccessorArgs<ia.next_compile_time_args_offset()>();
    const uint32_t tile_bytes = get_tile_size(0);
    const auto input=TensorAccessor(ia,get_arg_val<uint32_t>(0),tile_bytes);
    const auto output=TensorAccessor(oa,get_arg_val<uint32_t>(1),tile_bytes);
    const uint32_t end=get_arg_val<uint32_t>(3);
    for (uint32_t start=get_arg_val<uint32_t>(2);start<end;start+=16) {
        const uint32_t count=end-start<16 ? end-start : 16;
        const uint32_t local=get_write_ptr(0);
        uint32_t dst[16];
        for (uint32_t j=0;j<count;++j) {
            const uint32_t logical=start+j,column=logical%nt,k=(logical/nt)%kt;
            const uint32_t mapped=(logical/(kt*nt))*(kt*nt)+(column/24*kt+k)*24+column%24;
            noc_async_read(input.get_noc_addr(inverse ? mapped : logical),local+tile_bytes*j,tile_bytes);
            dst[j]=inverse ? logical : mapped;
        }
        noc_async_read_barrier();
        for (uint32_t j=0;j<count;++j)
            noc_async_write(local+tile_bytes*j,output.get_noc_addr(dst[j]),tile_bytes);
        noc_async_write_barrier();
    }
}
