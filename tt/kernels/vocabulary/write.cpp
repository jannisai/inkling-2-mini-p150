// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t kt = get_compile_time_arg_val(0);
    constexpr uint32_t strip = get_compile_time_arg_val(1);
    constexpr uint32_t nt = get_compile_time_arg_val(2);
    constexpr auto xacc = TensorAccessorArgs<3>();
    constexpr auto yacc = TensorAccessorArgs<xacc.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xacc, get_arg_val<uint32_t>(0), 2048);
#ifdef TARGET_ROW_COUNT
    const auto y = TensorAccessor(yacc, get_arg_val<uint32_t>(1), 64);
#else
    const auto y = TensorAccessor(yacc, get_arg_val<uint32_t>(1), 2048);
#endif
    uint32_t col = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3);
    const uint32_t step = get_arg_val<uint32_t>(4);
    cb_reserve_back(0, kt);
    const uint32_t dst = get_write_ptr(0);
    for (uint32_t k = 0; k < kt; ++k) {
        noc_async_read_tile(k, x, dst + k * 2048);
    }
    noc_async_read_barrier();
    cb_push_back(0, kt);

    for (uint32_t t = 0; t < n; ++t, col += step) {
        cb_wait_front(2, strip);
        const uint32_t src = get_read_ptr(2);
        for (uint32_t j = 0; j < strip; ++j) {
#ifdef SCATTER_VOCAB
            const uint32_t tile = get_arg_val<uint32_t>(5 + t * strip + j);
#else
            const uint32_t tile = col + j * 8;
#endif
            if (tile < nt) {
#ifdef TARGET_ROW_COUNT
                const uint32_t base = src + j * 2048;
                for (uint32_t r = 0; r < TARGET_ROW_COUNT; ++r) {
                    const uint32_t page = r * nt + tile;
                    const uint32_t start = base + (r >> 4) * 1024 + (r & 15) * 32;
                    const uint64_t target = y.get_noc_addr(page);
                    noc_async_write(start, target, 32);
                    noc_async_write(start + 512, target + 32, 32);
                }
#else
                noc_async_write_tile(tile, y, src + j * 2048);
#endif
            }
        }
        noc_async_write_barrier();
        cb_pop_front(2, strip);
    }
}
