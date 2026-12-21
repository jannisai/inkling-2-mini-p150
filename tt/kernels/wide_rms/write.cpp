// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
#if INK_COMMON
#include "../worker_range.hpp"
#endif
void kernel_main() {
    constexpr uint32_t cols=get_compile_time_arg_val(0), bytes=get_compile_time_arg_val(1);
    constexpr auto op=TensorAccessorArgs<2>();
    const auto out=TensorAccessor(op,(INK_COMMON ? get_common_arg_val<uint32_t>(3) : get_arg_val<uint32_t>(0)),bytes);
#if INK_COMMON
    const auto range=InkWorkerRange::current();
    const uint32_t first=range.first,end=range.stop;
#else
    const uint32_t first=get_arg_val<uint32_t>(1),end=get_arg_val<uint32_t>(2);
#endif
    for(uint32_t row=first;row<end;++row) {
        for(uint32_t i=0;i<cols;i+=RMS_WRITE) {
            cb_wait_front(2,RMS_WRITE);
            for(uint32_t j=0;j<RMS_WRITE;++j)
                noc_async_write(get_read_ptr(2)+j*bytes,out.get_noc_addr(row*cols+i+j),bytes);
            noc_async_write_barrier(); cb_pop_front(2,RMS_WRITE);
        }
    }
}
