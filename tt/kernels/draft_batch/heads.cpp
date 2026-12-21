// SPDX-License-Identifier: MIT
// Expand the packed DSpark block for batched attention. The last page of
// each context receives this block's K/V. Only its first eight rows are visible.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t B = get_compile_time_arg_val(0);
constexpr uint32_t CT = get_compile_time_arg_val(1) / 32;
constexpr uint32_t WORKERS = get_compile_time_arg_val(2);
constexpr uint32_t NT = (B + 3) / 4;
constexpr bool FOLD = get_compile_time_arg_val(3);
constexpr auto a = TensorAccessorArgs<4>();
}  // namespace

void kernel_main() {
    const uint32_t tile = get_write_ptr(0);
    constexpr uint32_t JOBS = (24 + 8 + 8) * 4;
    for (uint32_t job=get_arg_val<uint32_t>(0); job<B*JOBS; job+=WORKERS) {
        const uint32_t b = job / JOBS, column = job % 4, j = job % JOBS / 4;
        const uint32_t op = j < 24 ? 0 : (j < 32 ? 1 : 2);
        const uint32_t head = op ? j % 8 : j;
        const auto src = TensorAccessor(a, get_arg_val<uint32_t>(1 + op), 2048);
        const auto dst = TensorAccessor(a, get_arg_val<uint32_t>(4 + op), 2048);
        const uint32_t from = (head * NT + b / 4) * 4 + column;
        const uint32_t offset = (b & 2) * 512 + (b & 1) * 256;
        const uint32_t to = op ? ((b * 8 + head) * (CT + 1) + CT) * 4 + column
                               : (b * (FOLD ? 8 : 24) + (FOLD ? head / 3 : head)) * 4 + column;
        // Groups of three query heads address the same KV head. Place all
        // three eight-token queries into one 24-row attention tile.
        const uint32_t lane = FOLD && !op ? head % 3 : 0;
        const uint32_t shift = lane == 2 ? 1024 : lane * 256;
        noc_async_read(src.get_noc_addr(from, offset), tile, 256);
        noc_async_read(src.get_noc_addr(from, offset + 512), tile + 512, 256);
        noc_async_read_barrier();
        noc_async_write(tile, dst.get_noc_addr(to, shift), 256);
        noc_async_write(tile+512, dst.get_noc_addr(to, 512 + shift), 256);
        noc_async_write_barrier();
    }
}
