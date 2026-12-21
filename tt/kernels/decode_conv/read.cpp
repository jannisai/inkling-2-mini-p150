// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
#include "dispatch.hpp"

void kernel_main() {
    constexpr auto xa = TensorAccessorArgs<0>();
    constexpr auto ha = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ca = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    constexpr auto pa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xa, conv_address(0), 4096);
    const auto history = TensorAccessor(ha, conv_address(1), 4096);
    const auto current = TensorAccessor(ca, conv_address(2), 4096);
    const auto past = TensorAccessor(pa, conv_address(3), 4096);
    const auto range = conv_range(4);
    for (uint32_t column = range.first; column < range.stop; ++column) {
        cb_reserve_back(0, 4);
        cb_reserve_back(1, 4);
        const uint32_t values = get_write_ptr(0), weights = get_write_ptr(1);
        const auto h = history.get_noc_addr(column);
        for (uint32_t face = 0; face < 2; ++face) {
            const uint32_t offset = face * 1024;
            for (uint32_t lag = 0; lag < 3; ++lag) {
                noc_async_read(h + offset + lag * 64, values + lag * 4096 + offset, 64);
                noc_async_read(past.get_noc_addr(column) + offset + lag * 64, weights + lag * 4096 + offset, 64);
            }
            noc_async_read(x.get_noc_addr(column) + offset, values + 3 * 4096 + offset, 64);
            noc_async_read(current.get_noc_addr(column) + offset, weights + 3 * 4096 + offset, 64);
        }
#ifdef ARCHIVE_LAGS
        // The four displaced history vectors fit in rows 8..11 of a
        // temporary tile, beyond every live row of these convolutions.
        for (uint32_t f=0; f<2; ++f)
            noc_async_read(h+1024*f+(4-1)*64,values+1024*f+512,256);
#endif
        noc_async_read_barrier();
        // Each worker owns both faces of its history tile. All old rows are already in L1.
        for (uint32_t face = 0; face < 2; ++face) {
            const uint32_t offset = face * 1024;
            noc_async_write(values + 3 * 4096 + offset, h + offset, 64);
            noc_async_write(values + offset, h + offset + 64, 64);
            noc_async_write(values + 4096 + offset, h + offset + 128, 64);
#ifdef EXTRA_LAG
            noc_async_write(values + 2 * 4096 + offset, h + offset + 192, 64);
#endif
        }
#ifdef ARCHIVE_LAGS
        for (uint32_t f=0; f<2; ++f)
            noc_async_write(values+1024*f+512,h+1024*f+4*64,256);
#endif
        noc_async_write_barrier();
        cb_push_back(0, 4);
        cb_push_back(1, 4);
    }
}
