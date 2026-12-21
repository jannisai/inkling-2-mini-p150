// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t depth = get_compile_time_arg_val(0), queries = get_compile_time_arg_val(1);
    constexpr uint32_t row_tiles = get_compile_time_arg_val(2), cols = get_compile_time_arg_val(3);
    constexpr auto params = TensorAccessorArgs<4>();
    const auto gains = TensorAccessor(params, get_arg_val<uint32_t>(0), 4096);
    const uint32_t first = get_arg_val<uint32_t>(1), end = get_arg_val<uint32_t>(2);
    const uint32_t scratch = get_write_ptr(3);
    uint32_t old_row = row_tiles;
    for (uint32_t tile = first; tile < end; ++tile) {
        const uint32_t row = tile / cols;
        if (old_row != row) {
            for (uint32_t k = 0; k < depth; ++k)
                noc_async_read(gains.get_noc_addr(k*row_tiles+row), scratch+k*4096, 4096);
            noc_async_read_barrier();
            invalidate_l1_cache();
            old_row = row;
        }
        for (uint32_t q = 0; q < queries; ++q) {
            for (uint32_t k = 0; k < depth; ++k) {
                const auto state = TensorAccessor(params, get_arg_val<uint32_t>(3+k), 4096);
                cb_reserve_back(0, 1);
                cb_reserve_back(1, 1);
                noc_async_read(state.get_noc_addr(tile), get_write_ptr(0), 4096);
                const auto* coeff = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch+k*4096);
                auto* scale = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(1));
                for (uint32_t r = 0; r < 32; ++r) {
                    const uint32_t offset = (r/16)*512 + (r%16)*16;
                    const uint32_t v = coeff[offset+get_arg_val<uint32_t>(3+depth)+q];
                    for (uint32_t c = 0; c < 16; ++c) {
                        scale[offset+c] = v;
                        scale[offset+256+c] = v;
                    }
                }
                noc_async_read_barrier();
                cb_push_back(0, 1);
                cb_push_back(1, 1);
            }
        }
    }
}
