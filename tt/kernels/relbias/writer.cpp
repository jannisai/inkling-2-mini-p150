// SPDX-License-Identifier: MIT
//
// relbias writer: stores each finished 32-slot tile of the mask [1,1,H,s] (bfloat16) in the output tensor.
// The tiles are complete tiles of the output layout (head h on tile row h), so each is one 2 KB transfer.
//
// Written against tt-metal main 4e703b1 from tt-metal's own headers.
//
// Compile-time args: 0 cb_out, 1 output tiles, 2 cores, 3 grid_x, then TensorAccessorArgs(out)
// Common runtime args: 0 output address

#include "assignment.h"
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t CB_OUT = get_compile_time_arg_val(0);
constexpr uint32_t N_TILES = get_compile_time_arg_val(1);
constexpr uint32_t N_CORES = get_compile_time_arg_val(2);
constexpr uint32_t GRID_X = get_compile_time_arg_val(3);
constexpr auto out_args = TensorAccessorArgs<4>();
constexpr uint32_t BF16_TILE = 32 * 32 * 2;
}  // namespace

void kernel_main() {
    const auto job = relbias::assignment(get_absolute_logical_y() * GRID_X + get_absolute_logical_x(), N_CORES);
    const uint32_t task = job.local;
    const uint32_t first = N_TILES * task / N_CORES;
    const uint32_t end = N_TILES * (task + 1) / N_CORES;
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(1 * job.request + 0), BF16_TILE);
    for (uint32_t tile = first; tile < end; ++tile) {
        cb_wait_front(CB_OUT, 1);
        noc_async_write(get_read_ptr(CB_OUT), out.get_noc_addr(tile), BF16_TILE);
        noc_async_write_barrier();                                  // the page is reused by the next tile
        cb_pop_front(CB_OUT, 1);
    }
}
