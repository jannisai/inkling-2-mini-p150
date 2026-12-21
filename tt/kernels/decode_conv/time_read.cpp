// SPDX-License-Identifier: MIT
// Each team owns one K or V history. Put prior and candidate rows
// in time order, including any rollback archive. Present four shifted
// windows to the same per-element computation as single-row verification.
#include "api/dataflow/dataflow_api.h"
#include "../projection_row.hpp"
#include "dispatch.hpp"

void kernel_main() {
    constexpr auto xa = TensorAccessorArgs<0>();
    constexpr auto ha = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto sa = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    constexpr auto da = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    constexpr uint32_t n = INK_VERIFY_SPAN;
#ifdef ARCHIVE_LAGS
    constexpr uint32_t prior=7;
#else
    constexpr uint32_t prior=3;
#endif
    static_assert(n>=2 && n<=prior+1);
    const auto hist = TensorAccessor(ha,conv_address(1),4096);
    const auto stat = TensorAccessor(sa,conv_address(2),4096);
    const auto range = conv_range(0);
    const uint32_t base = get_write_ptr(6);
    const uint32_t weights = base+2048, bias = base+3072;
    for (uint32_t col=range.first; col<range.stop; ++col) {
        const uint32_t head = col/4;
        const uint64_t previous = hist.get_noc_addr(col);
        cb_reserve_back(0,4);
        cb_reserve_back(1,4);
        cb_reserve_back(5,4);
        const uint32_t v=get_write_ptr(0), w=get_write_ptr(1), coeff=get_write_ptr(5);
        for (uint32_t face=0; face<2; ++face) {
            for (uint32_t lag=0; lag<prior; ++lag)
                noc_async_read(previous+1024*face+lag*64,base+1024*face+64*(prior-1-lag),64);
            noc_async_read(stat.get_noc_addr(col,face*1024),weights+512*face,256);
        }
        for (uint32_t j=0; j<n; ++j) {
            const auto x=TensorAccessor(xa,conv_address(4*j));
            const auto dyn=TensorAccessor(da,conv_address(4*j+3),4096);
            for (uint32_t face=0; face<2; ++face)
                noc_async_read(x.get_noc_addr(col,face*projection_face_bytes(xa)),base+1024*face+(j+prior)*64,64);
            noc_async_read(dyn.get_noc_addr(0,1024*(head/4)),bias+64*j,64);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t lag=0; lag<4; ++lag) {
            for (uint32_t face=0; face<2; ++face) {
                const uint32_t part=lag*4096+face*1024;
                noc_async_read(get_noc_addr(base+1024*face+64*(prior-lag)),v+part,64*n);
                for (uint32_t j=0; j<n; ++j)
                    noc_async_read(get_noc_addr(weights+512*face+lag*64),w+part+j*64,64);
                if (lag<3
#ifdef EXTRA_LAG
                    || lag==3
#endif
                ) {
                    noc_async_write(base+1024*face+64*(prior-1+n-lag),previous+1024*face+64*lag,64);
                }
            }
            for (uint32_t j=0; j<n; ++j) {
                const uint32_t tap = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bias+64*j)[4*(head%4)+lag];
                auto* c = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(coeff+4096*lag+64*j);
                #pragma GCC unroll 16
                for (uint32_t x=0; x<16; ++x) {
                    c[x]=tap;
                    c[256+x]=tap;
                }
            }
        }
#ifdef ARCHIVE_LAGS
        // Rows 4..7 hold the displaced inputs needed by a partial
        // rollback. Only 0..2 are visible to the next live convolution.
        for (uint32_t face=0; face<2; ++face)
            for (uint32_t lag=4; lag<8; ++lag)
                noc_async_write(base+1024*face+64*(prior-1+n-lag),previous+1024*face+64*lag,64);
#endif
        noc_async_read_barrier();
        cb_push_back(0,4);
        cb_push_back(1,4);
        cb_push_back(5,4);
        noc_async_write_barrier();
    }
}
