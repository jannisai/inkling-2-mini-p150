// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t rows=get_compile_time_arg_val(0),cols=get_compile_time_arg_val(1);
    constexpr auto p=TensorAccessorArgs<2>();
    const auto out=TensorAccessor(p,get_arg_val<uint32_t>(2),4096);
    for(uint32_t t=get_arg_val<uint32_t>(0);t<get_arg_val<uint32_t>(1);++t) {
        cb_wait_front(2,1);
#ifdef SINGLE_ROW_IO
        for (uint32_t face=0;face<=1024;face+=1024) {
            noc_async_write(get_read_ptr(2)+face,out.get_noc_addr(t%rows*cols+t/rows,face),64);
#ifdef REQUEST_ROWS
            for (uint32_t r=1;r<REQUEST_ROWS;++r) {
                const auto dest=TensorAccessor(p,get_arg_val<uint32_t>(2+r),4096);
                noc_async_write(get_read_ptr(2)+face+r*64,dest.get_noc_addr(t,face),64);
            }
#endif
        }
#else
        noc_async_write(get_read_ptr(2),out.get_noc_addr(t%rows*cols+t/rows),4096);
#endif
        noc_async_write_barrier(); cb_pop_front(2,1);
    }
}
