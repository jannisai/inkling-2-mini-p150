// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
#ifdef INK_SUM_COMMON
#include "../worker_range.hpp"
#endif

void kernel_main() {
    constexpr uint32_t strip=get_compile_time_arg_val(0);
    constexpr auto args=TensorAccessorArgs<1>();
#ifdef INK_SUM_COMMON
    const auto out = TensorAccessor(args, get_common_arg_val<uint32_t>(3), 2048);
    const auto range = InkWorkerRange::current();
    const uint32_t begin = range.first, end = range.stop;
#else
    const auto out=TensorAccessor(args,get_arg_val<uint32_t>(0),2048);
    const uint32_t begin=get_arg_val<uint32_t>(1),end=get_arg_val<uint32_t>(2);
#endif
    for (uint32_t job=begin;job<end;++job) {
        cb_wait_front(2,strip);
        const uint32_t addr=get_read_ptr(2);
        for (uint32_t j=0;j<strip;++j)
            noc_async_write(addr+j*2048,out.get_noc_addr(job*strip+j),2048);
        noc_async_write_barrier();
        cb_pop_front(2,strip);
    }
}
