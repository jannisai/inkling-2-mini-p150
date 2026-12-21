// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto in = TensorAccessorArgs<0>();
    const auto gu = TensorAccessor(in,get_arg_val<uint32_t>(0),2048);
    const uint32_t start=get_arg_val<uint32_t>(2), finish=get_arg_val<uint32_t>(3);
    const uint32_t n=finish-start;
    cb_reserve_back(0,n*2);
    const uint32_t base=get_write_ptr(0);
    for (uint32_t j=0; j<n; ++j) {
        const uint32_t col=start+j;
        const uint32_t tile=col+(col/288)*288;
        noc_async_read(gu.get_noc_addr(tile),base+4096*j,2048);
        noc_async_read(gu.get_noc_addr(tile+288),base+4096*j+2048,2048);
    }
    noc_async_read_barrier();
    cb_push_back(0,n*2);
}
