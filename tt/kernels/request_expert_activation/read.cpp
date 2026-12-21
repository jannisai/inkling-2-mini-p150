// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t requests = get_compile_time_arg_val(0), cols = 36;
    constexpr auto args = TensorAccessorArgs<1>();
    const uint32_t first = get_arg_val<uint32_t>(requests), stop = get_arg_val<uint32_t>(requests + 1);
    for (uint32_t job = first; job < stop; ++job) {
        const uint32_t pair = job / cols, col = job % cols;
        cb_reserve_back(0, 2);
        const uint32_t dst = get_write_ptr(0);
        // Four CB pages rotate as two pairs. Once initialized, never write the
        // odd rows again. This makes the packed output's padding deterministic.
        if (job - first < 2) {
            for (uint32_t offset = 0; offset < 4096; offset += MEM_ZEROS_SIZE) {
                const uint32_t remain = 4096 - offset;
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst + offset, remain < MEM_ZEROS_SIZE ? remain : MEM_ZEROS_SIZE);
            }
            noc_async_read_barrier();
        }
        for (uint32_t member = 0; member < 2; ++member) {
            // An odd count leaves the last pair's second half without a request: its rows keep what the page held,
            // the writer does not store them and no reader of the packed tile reads them.
            if (2 * pair + member >= requests) continue;
            auto gu = TensorAccessor(args, get_arg_val<uint32_t>(2 * pair + member), 2048);
            for (uint32_t expert = 0; expert < 8; ++expert) {
                for (uint32_t part = 0; part < 2; ++part) {
                    const uint32_t tile = (2 * expert + part) * cols + col;
                    for (uint32_t face = 0; face < 2; ++face) {
                        // Each request occupies the even rows of its own 16-row half.
                        const uint32_t offset = member * 1024 + face * 512 + expert * 64;
                        noc_async_read(gu.get_noc_addr(tile, face * 512), dst + part * 2048 + offset, 32);
                    }
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(0, 2);
    }
}
