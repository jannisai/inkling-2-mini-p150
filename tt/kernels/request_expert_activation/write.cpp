// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t requests = get_compile_time_arg_val(0), cols = 36;
    constexpr bool packed = get_compile_time_arg_val(1) != 0;
    constexpr auto args = TensorAccessorArgs<2>();
    constexpr uint32_t destinations = packed ? 1 : requests;
    const uint32_t first = get_arg_val<uint32_t>(destinations), stop = get_arg_val<uint32_t>(destinations + 1);
    uint32_t stage = 0;
    if constexpr (!packed) {
        cb_reserve_back(3, 8);
        stage = get_write_ptr(3);
        for (uint32_t off = 0; off < 8 * 2048; off += MEM_ZEROS_SIZE) {
            const uint32_t remain = 8 * 2048 - off;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), stage + off, remain < MEM_ZEROS_SIZE ? remain : MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
    }
    for (uint32_t job = first; job < stop; ++job) {
        cb_wait_front(2, 1);
        const uint32_t src = get_read_ptr(2);
        if constexpr (packed) {
            auto out = TensorAccessor(args, get_arg_val<uint32_t>(0), 2048);
            noc_async_write(src, out.get_noc_addr(job), 2048);
            noc_async_write_barrier();
        } else {
            invalidate_l1_cache();
            const uint32_t pair = job / cols, col = job % cols;
            for (uint32_t member = 0; member < 2; ++member) {
                if (2 * pair + member >= requests) continue;    // the half of an odd count without a request
                auto out = TensorAccessor(args, get_arg_val<uint32_t>(2 * pair + member), 2048);
                for (uint32_t expert = 0; expert < 8; ++expert) {
                    for (uint32_t face = 0; face < 2; ++face) {
                        auto origin = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                            src + member * 1024 + face * 512 + expert * 64);
                        auto destination = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + expert * 2048 + face * 512);
                        for (uint32_t i = 0; i < 8; ++i) destination[i] = origin[i];
                    }
                    noc_async_write(stage + expert * 2048, out.get_noc_addr(expert * cols + col), 2048);
                }
                noc_async_write_barrier();
            }
        }
        cb_pop_front(2, 1);
    }
    if constexpr (!packed) cb_push_back(3, 8);
}
