// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t nt=get_compile_time_arg_val(0), strip=get_compile_time_arg_val(1);
    constexpr auto args=TensorAccessorArgs<2>();
    const uint32_t bytes=get_tile_size(2);
    const auto y=TensorAccessor(args,get_arg_val<uint32_t>(0),bytes);
    cb_wait_front(5,1); invalidate_l1_cache();
    const auto* bounds=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(5));
    const uint32_t first=bounds[0],end=bounds[1],pad_start=bounds[2],pad_end=bounds[3];
    const uint32_t col=get_arg_val<uint32_t>(3);
    cb_pop_front(5,1);
    for (uint32_t g=first;g<end;++g) {
        cb_wait_front(2,strip);
        const uint32_t addr=get_read_ptr(2);
        for (uint32_t j=0;j<strip;++j)
            noc_async_write(addr+j*bytes,y.get_noc_addr(g*nt+col+j),bytes);
        noc_async_write_barrier();
        cb_pop_front(2,strip);
    }
    const uint32_t zero=get_write_ptr(6);
    auto* tile=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero);
    for(uint32_t i=0;i<bytes/4;++i) tile[i]=0;
    for(uint32_t g=pad_start;g<pad_end;++g)
        for(uint32_t j=0;j<strip;++j)
            noc_async_write(zero,y.get_noc_addr(g*nt+col+j),bytes);
    noc_async_write_barrier();
}
