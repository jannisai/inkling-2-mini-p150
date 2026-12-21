// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
#include "../worker_range.hpp"

void kernel_main() {
    constexpr uint32_t live = get_compile_time_arg_val(0);
    constexpr uint32_t width = get_compile_time_arg_val(1);
    constexpr uint32_t line = 16 * sizeof(float);
    constexpr uint32_t panel = width * line;
    static_assert(live >= 1 && live <= width && (width == 4 || width == 8));
    constexpr bool separate = get_compile_time_arg_val(2) != 0;
    constexpr uint32_t first_dst = separate ? 3 * live + 4 : 7;
    constexpr auto tensor = TensorAccessorArgs<3>();
    const auto range = InkWorkerRange::current();
    const uint32_t local = get_write_ptr(0);
    // Each tap owns the top rows of two aligned 16-column faces.
    for (uint32_t k = range.first; k < range.stop; ++k) {
        for (uint32_t t = 0; t < 4; ++t) {
            const uint32_t first = separate ? 3 + t * live : 3 + t;
            const uint32_t pieces = separate && t < 3 ? live : 1;
            for (uint32_t j = 0; j < pieces; ++j) {
                const auto src = TensorAccessor(tensor, get_common_arg_val<uint32_t>(first + j), 4096);
                const uint64_t base = src.get_noc_addr(k);
                const uint32_t size = pieces == 1 ? live * line : line;
                const uint32_t tmp = local + 2 * t * panel + j * line;
                noc_async_read(base, tmp, size);
                noc_async_read(base + 1024, tmp + panel, size);
            }
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t tmp = local + (2 * t + face) * panel;
                // The preceding verification may have used a wider block.
                if constexpr (live < width) {
                    for (uint32_t pos = live * line; pos < panel; pos += MEM_ZEROS_SIZE) {
                        const uint32_t n = panel - pos;
                        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), tmp + pos,
                                       n < MEM_ZEROS_SIZE ? n : MEM_ZEROS_SIZE);
                    }
                }
            }
        }
        noc_async_read_barrier();
        for (uint32_t t = 0; t < 4; ++t) {
            const auto dst = TensorAccessor(tensor, get_common_arg_val<uint32_t>(first_dst + t), 4096);
            const uint64_t base = dst.get_noc_addr(k);
            for (uint32_t face = 0; face < 2; ++face) {
                noc_async_write(local + (2 * t + face) * panel, base + face * 1024, panel);
            }
        }
        noc_async_write_barrier();
    }
}
