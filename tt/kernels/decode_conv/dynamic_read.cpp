// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
#include "../projection_row.hpp"
#include "dispatch.hpp"

void kernel_main() {
    constexpr auto xa = TensorAccessorArgs<0>();
    constexpr auto ha = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto sa = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    constexpr auto da = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xa, conv_address(0));
    const auto hist = TensorAccessor(ha, conv_address(1), 4096);
    const auto stat = TensorAccessor(sa, conv_address(2), 4096);
    const auto dyn = TensorAccessor(da, conv_address(3), 4096);
    const auto range = conv_range(4);
    for (uint32_t col=range.first; col<range.stop; ++col) {
        cb_reserve_back(0,4); cb_reserve_back(1,4); cb_reserve_back(5,4);
        const uint32_t v=get_write_ptr(0), w=get_write_ptr(1), coeff=get_write_ptr(5);
        const uint32_t head=col/4;
        // Scratch at row one, outside the logical output. Read one aligned row of the tap tile.
        noc_async_read(dyn.get_noc_addr(0,1024*(head/4)),coeff+64,64);
        const auto h=hist.get_noc_addr(col);
        for (uint32_t face=0;face<2;++face) {
            const uint32_t off=face*1024;
            noc_async_read(x.get_noc_addr(col,face*projection_face_bytes(xa)),v+off,64);
            for (uint32_t lag=0;lag<4;++lag) {
                noc_async_read(stat.get_noc_addr(col,off+lag*64),w+4096*lag+off,64);
                if (lag) noc_async_read(h+off+(lag-1)*64,v+4096*lag+off,64);
            }
        }
#ifdef ARCHIVE_LAGS
        // The four displaced history vectors fit in rows 8..11 of a
        // temporary tile, beyond every live row of these convolutions.
        for (uint32_t f=0; f<2; ++f)
            noc_async_read(h+1024*f+(4-1)*64,v+1024*f+512,256);
#endif
        noc_async_read_barrier();
        invalidate_l1_cache();
        auto taps=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(coeff+64)+(head%4)*4;
        for (uint32_t lag=0;lag<4;++lag) {
            const uint32_t tap=taps[lag];
            for (uint32_t face=0;face<2;++face) {
                auto row=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(coeff+lag*4096+face*1024);
                for (uint32_t j=0;j<16;++j) row[j]=tap;
            }
        }
        for (uint32_t face=0;face<2;++face)
#ifdef EXTRA_LAG
            for (uint32_t lag=0;lag<4;++lag)
#else
            for (uint32_t lag=0;lag<3;++lag)
#endif
                noc_async_write(v+4096*lag+face*1024,h+face*1024+64*lag,64);
#ifdef ARCHIVE_LAGS
        for (uint32_t f=0; f<2; ++f)
            noc_async_write(v+1024*f+512,h+1024*f+4*64,256);
#endif
        noc_async_write_barrier();
        cb_push_back(0,4); cb_push_back(1,4); cb_push_back(5,4);
    }
}
