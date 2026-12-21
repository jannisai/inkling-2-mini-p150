// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto sa=TensorAccessorArgs<0>();
    constexpr auto ia=TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    constexpr auto oa=TensorAccessorArgs<ia.next_compile_time_args_offset()>();
    constexpr auto ga=TensorAccessorArgs<oa.next_compile_time_args_offset()>();
    const auto scores=TensorAccessor(sa,get_arg_val<uint32_t>(0),4096);
    const auto indices=TensorAccessor(ia,get_arg_val<uint32_t>(1),4096);
    const auto ids=TensorAccessor(oa,get_arg_val<uint32_t>(2),16);
    const auto gains=TensorAccessor(ga,get_arg_val<uint32_t>(3),4096);
    const uint32_t tile=get_write_ptr(0), scratch=tile+4096;
    auto* selected=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    auto* output=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
    auto* packed=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch+64);
    for(uint32_t i=0;i<1024;++i) output[i]=0;
    noc_async_read(indices.get_noc_addr(0),scratch,32);
    for(uint32_t t=0;t<4;++t) {
        noc_async_read(scores.get_noc_addr(t),scratch+128+t*128,64);
        noc_async_read(scores.get_noc_addr(t)+1024,scratch+192+t*128,64);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    auto* values=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch+128);
    for(uint32_t i=0;i<8;++i) {
        const uint32_t id=selected[i];
        packed[i]=id;
        output[i]=values[id] & 0xffffc000u;
    }
    noc_async_write(scratch+64,ids.get_noc_addr(0),16);
    noc_async_write(tile,gains.get_noc_addr(0),4096);
    noc_async_write_barrier();
}
