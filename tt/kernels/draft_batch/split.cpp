// SPDX-License-Identifier: MIT
// Move complete head tiles of a DSpark projection straight into head-major
// order. The height is unchanged. No activation arithmetic or reduction.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t ROWS = get_compile_time_arg_val(0);
constexpr uint32_t HEADS = get_compile_time_arg_val(1);
constexpr uint32_t WORKERS = get_compile_time_arg_val(2);
constexpr uint32_t SPLIT_TILES = ROWS * HEADS * 4;
constexpr uint32_t Q = HEADS - 16;
constexpr auto spec = TensorAccessorArgs<3>();
constexpr uint32_t TILE = 2048;
constexpr uint32_t RUN = 8;
}

void kernel_main() {
    const auto source = TensorAccessor(spec, get_arg_val<uint32_t>(1), TILE);
    const uint32_t buffer = get_write_ptr(0);
    for (uint32_t lo = get_arg_val<uint32_t>(0); lo < SPLIT_TILES; lo += RUN * WORKERS) {
        for (uint32_t i = 0; i < RUN && lo + WORKERS * i < SPLIT_TILES; ++i) {
            noc_async_read(source.get_noc_addr(lo + WORKERS * i), buffer + i*TILE, TILE);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < RUN && lo + WORKERS * i < SPLIT_TILES; ++i) {
            const uint32_t t = lo + WORKERS*i;
            const uint32_t h = (t/4) % HEADS;
            const uint32_t index = h < Q ? 0 : 1 + (h-Q)/8;
            const uint32_t local_h = h < Q ? h : (h-Q)%8;
            const uint32_t to = (local_h * ROWS + t/(HEADS*4))*4 + t%4;
            const auto out = TensorAccessor(spec, get_arg_val<uint32_t>(2+index), TILE);
            noc_async_write(buffer+i*TILE, out.get_noc_addr(to), TILE);
        }
        noc_async_write_barrier();
    }
}
