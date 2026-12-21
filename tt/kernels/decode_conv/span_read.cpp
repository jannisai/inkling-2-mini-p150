// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
#include "dispatch.hpp"

void kernel_main() {
    constexpr uint32_t rows=get_compile_time_arg_val(0);
    constexpr auto xa=TensorAccessorArgs<1>();
    constexpr auto ha=TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ca=TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    constexpr auto pa=TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const auto x=TensorAccessor(xa,conv_address(0),4096);
    const auto hist=TensorAccessor(ha,conv_address(1),4096);
    const auto cur=TensorAccessor(ca,conv_address(2),4096);
    const auto past=TensorAccessor(pa,conv_address(3),4096);
#ifdef ADD_RESIDUAL
    constexpr auto ra=TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    const auto residual=TensorAccessor(ra,conv_address(4),4096);
    constexpr uint32_t base=5;
#else
    constexpr uint32_t base=4;
#endif
    const auto range = conv_range(base);
    for (uint32_t col=range.first; col<range.stop; ++col) {
        cb_reserve_back(0,4);cb_reserve_back(1,4);
        const uint32_t v=get_write_ptr(0),w=get_write_ptr(1);
#ifdef ADD_RESIDUAL
        cb_reserve_back(7,1);
        noc_async_read(residual.get_noc_addr(col),get_write_ptr(7),4096);
#endif
        for (uint32_t face=0;face<2;++face) {
            const uint32_t off=face*1024;
            for (uint32_t row=0;row<rows;++row) {
                for (uint32_t tap=0;tap<4;++tap) {
                    const int from=tap==3 ? int(row) : int(row)-int(tap)-1;
                    const uint32_t dest=4096*tap+off+row*64;
                    noc_async_read(from>=0 ? x.get_noc_addr(col,off+from*64)
                                           : hist.get_noc_addr(col,off+(-from-1)*64), v+dest,64);
                    noc_async_read(tap==3 ? cur.get_noc_addr(col,off)
                                          : past.get_noc_addr(col,off+tap*64), w+dest,64);
                }
            }
        }
#ifdef ARCHIVE_LAGS
        // The four displaced history vectors fit in rows 8..11 of a
        // temporary tile, beyond every live row of these convolutions.
        for (uint32_t f=0; f<2; ++f)
            noc_async_read(hist.get_noc_addr(col)+1024*f+(4-rows)*64,v+1024*f+512,256);
#endif
        noc_async_read_barrier();
#ifdef EXTRA_LAG
        for (uint32_t j=0;j<4;++j) {
#else
        for (uint32_t j=0;j<3;++j) {
#endif
            const int t=int(rows)-1-int(j);
            const uint32_t selected=t>=0 ? 3*4096+64*t : (-t-1)*4096;
            for (uint32_t face=0;face<2;++face)
                noc_async_write(v+selected+face*1024,hist.get_noc_addr(col,64*j+face*1024),64);
        }
#ifdef ARCHIVE_LAGS
        for (uint32_t f=0; f<2; ++f)
            noc_async_write(v+1024*f+512,hist.get_noc_addr(col)+1024*f+4*64,256);
#endif
        noc_async_write_barrier();cb_push_back(0,4);cb_push_back(1,4);
#ifdef ADD_RESIDUAL
        cb_push_back(7,1);
#endif
    }
}
