// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto args=TensorAccessorArgs<0>();
    const auto before=TensorAccessor(args,get_arg_val<uint32_t>(0),4096);
    const uint32_t evaluated=get_arg_val<uint32_t>(1), keep=get_arg_val<uint32_t>(2);
    const uint32_t records=get_arg_val<uint32_t>(3);
    cb_reserve_back(0,1);
    const uint32_t tmp=get_write_ptr(0);
    for (uint32_t rec=0;rec<records;++rec) {
        const uint32_t arg=4+5*rec, image=get_arg_val<uint32_t>(arg+1), stride=get_arg_val<uint32_t>(arg+2);
        const auto state=TensorAccessor(args,get_arg_val<uint32_t>(arg),4096);
        for (uint32_t col=get_arg_val<uint32_t>(arg+3);col<get_arg_val<uint32_t>(arg+4);++col) {
            // The live source is always an older lag than its destination. Ascending writes preserve it.
            for (uint32_t lag=0;lag<3;++lag) {
                const bool live=lag<keep;
                const uint32_t from=live ? evaluated-keep+lag : lag-keep;
                if (stride) {
                    const uint32_t page=col+from*stride;
                    noc_async_read(live?state.get_noc_addr(page):before.get_noc_addr(image+page),tmp,4096);
                    noc_async_read_barrier();
                    noc_async_write(tmp,state.get_noc_addr(col+lag*stride),4096);
                } else {
                    for (uint32_t face=0;face<2;++face) {
                        const uint32_t off=face*1024+from*64;
                        noc_async_read(live?state.get_noc_addr(col,off):before.get_noc_addr(image+col,off),tmp+64*face,64);
                    }
                    noc_async_read_barrier();
                    for (uint32_t face=0;face<2;++face)
                        noc_async_write(tmp+64*face,state.get_noc_addr(col,face*1024+lag*64),64);
                }
                noc_async_write_barrier();
            }
        }
    }
    cb_push_back(0,1);
}
