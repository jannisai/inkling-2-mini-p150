// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
#if INK_COMMON
#include "../worker_range.hpp"
#endif
void kernel_main() {
    constexpr uint32_t cols=get_compile_time_arg_val(0);
    constexpr auto xp=TensorAccessorArgs<1>();
    const auto x=TensorAccessor(xp,(INK_COMMON ? get_common_arg_val<uint32_t>(3) : get_arg_val<uint32_t>(0)),4096);
#ifdef WIDE_WEIGHT
    constexpr auto wp=TensorAccessorArgs<xp.next_compile_time_args_offset()>();
    const auto weight=TensorAccessor(wp,(INK_COMMON ? get_common_arg_val<uint32_t>(4) : get_arg_val<uint32_t>(3)),4096);
#ifdef RMS_SCALE_PANEL
    constexpr uint32_t size=cols/6;
#else
    constexpr uint32_t size=cols;
#endif
    cb_reserve_back(3,size);
    for (uint32_t i=0; i<size; ++i) {
        const auto src = weight.get_noc_addr(i);
        const uint32_t dst = get_write_ptr(3)+i*4096;
#ifdef WIDE_BCAST_WEIGHT
        // The SFPU consumes row zero only. One aligned 16-element
        // transfer per upper face replaces a full repeated FP32 tile.
        noc_async_read(src, dst, 64);
        noc_async_read(src + 1024, dst + 1024, 64);
#else
        noc_async_read(src, dst, 4096);
#endif
    }
    noc_async_read_barrier(); cb_push_back(3,size);
#endif
#if INK_COMMON
    const auto range=InkWorkerRange::current();
    const uint32_t first=range.first,end=range.stop;
#else
    const uint32_t first=get_arg_val<uint32_t>(1),end=get_arg_val<uint32_t>(2);
#endif
    for(uint32_t row=first;row<end;++row) {
        static_assert(cols % RMS_STRIPE == 0);
        for (uint32_t t = 0; t < cols; t += RMS_STRIPE) {
            cb_reserve_back(0, RMS_STRIPE);
            const uint32_t ptr = get_write_ptr(0);
            for (uint32_t i = 0; i < RMS_STRIPE; ++i)
                noc_async_read(x.get_noc_addr(row * cols + t + i), ptr + i * 4096, 4096);
            noc_async_read_barrier();
            cb_push_back(0, RMS_STRIPE);
        }
    }
}
