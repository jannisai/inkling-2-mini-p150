// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t mask = get_compile_time_arg_val(0);
    constexpr auto sa=TensorAccessorArgs<1>();
    constexpr auto ia=TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    constexpr auto oa=TensorAccessorArgs<ia.next_compile_time_args_offset()>();
    const auto scores=TensorAccessor(sa,get_arg_val<uint32_t>(0),512);
    const auto ids=TensorAccessor(ia,get_arg_val<uint32_t>(1),256);
    const auto out=TensorAccessor(oa,get_arg_val<uint32_t>(2),256);
    const uint32_t start=get_arg_val<uint32_t>(3), end=get_arg_val<uint32_t>(4);
    const uint32_t saddr=get_write_ptr(0),iaddr=get_write_ptr(1);
    const auto* s=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(saddr);
    auto* indices=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(iaddr);
    for (uint32_t g=start;g<end;++g) {
        noc_async_read(ids.get_noc_addr(g),iaddr,256);
        for (uint32_t j=0;j<8;++j)
            noc_async_read(scores.get_noc_addr(8*g+j),saddr+j*512,512);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t j=0;j<8;++j)
            for (uint32_t k=0;k<8;++k) indices[j*8+k]=s[j*128+indices[j*8+k]] & mask;
        noc_async_write(iaddr,out.get_noc_addr(g),256);
        noc_async_write_barrier();
    }
}
