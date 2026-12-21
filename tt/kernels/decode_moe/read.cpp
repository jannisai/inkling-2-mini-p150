// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
#ifdef INK_SUM_COMMON
#include "../worker_range.hpp"
#endif

void kernel_main() {
    constexpr uint32_t cols=get_compile_time_arg_val(0);
    constexpr auto ra=TensorAccessorArgs<1>();
    constexpr auto ga=TensorAccessorArgs<ra.next_compile_time_args_offset()>();
#ifdef INK_SUM_COMMON
    const auto rows = TensorAccessor(ra, get_common_arg_val<uint32_t>(3), 2048);
    const auto gains = TensorAccessor(ga, get_common_arg_val<uint32_t>(4), 4096);
    const auto range = InkWorkerRange::current();
    for (uint32_t col = range.first; col < range.stop; ++col) {
#else
    const auto rows=TensorAccessor(ra,get_arg_val<uint32_t>(0),2048);
    const auto gains=TensorAccessor(ga,get_arg_val<uint32_t>(1),4096);
    for(uint32_t col=get_arg_val<uint32_t>(2);col<get_arg_val<uint32_t>(3);++col){
#endif
        cb_reserve_back(0,8);
        cb_reserve_back(1,1);
        noc_async_read(gains.get_noc_addr(0),get_write_ptr(1),32);
        for(uint32_t k=0;k<8;++k)
            noc_async_read(rows.get_noc_addr(k*cols+col),get_write_ptr(0)+k*2048,2048);
        noc_async_read_barrier();
        cb_push_back(0,8);
        cb_push_back(1,1);
    }
}
