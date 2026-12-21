// SPDX-License-Identifier: MIT
// Materialize just the leading slot's short proposal context. Two workers
// share each head of each matrix. Reserve the final key chunk for draft heads.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    // Each 32 x 128 strip has four tiles. Express strides in tiles.
    constexpr uint32_t L = get_compile_time_arg_val(0) / 8;
    constexpr uint32_t G = get_compile_time_arg_val(1) / 8;
    constexpr uint32_t P = get_compile_time_arg_val(2) / 8;
    constexpr uint32_t valid = get_compile_time_arg_val(3) / 8;
    constexpr uint32_t WORKERS = get_compile_time_arg_val(4);
    constexpr auto fmt = TensorAccessorArgs<5>();
    static_assert(P <= L && P <= G && P % 4 == 0 && P >= 8 && P <= 128);
    static_assert(valid % 4 == 0 && valid >= 4 && valid <= P - 4);
    const uint32_t buf = get_write_ptr(0);
    for (uint32_t job = get_arg_val<uint32_t>(0); job < 96; job += WORKERS) {
        const uint32_t half = job % 2, h = job / 2 % 8, group = job / 16;
        const uint32_t stride = group == 2 || group == 3 ? G : L;
        const auto src = TensorAccessor(fmt, get_arg_val<uint32_t>(1 + group), 2048);
        const auto dst = TensorAccessor(fmt, get_arg_val<uint32_t>(7 + group), 2048);
        constexpr uint32_t TILES = valid / 2;
        const uint32_t lo = half * TILES;
        for (uint32_t i = 0; i < TILES; ++i) {
            noc_async_read(src.get_noc_addr(h * stride + lo + i), buf + 2048 * i, 2048);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < TILES; ++i) {
            noc_async_write(buf + 2048 * i, dst.get_noc_addr(h * P + lo + i), 2048);
        }
        noc_async_write_barrier();
    }
}
