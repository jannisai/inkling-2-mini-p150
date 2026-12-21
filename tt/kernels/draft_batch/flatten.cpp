// SPDX-License-Identifier: MIT
// DSpark attention to the output projection. One job assembles the rows
// for a 32-wide slice of one query head, without a padded transpose.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t slots = get_compile_time_arg_val(0);
constexpr uint32_t folded = get_compile_time_arg_val(1);
constexpr uint32_t choices = get_compile_time_arg_val(2);
constexpr uint32_t workers = get_compile_time_arg_val(3);
constexpr auto layout = TensorAccessorArgs<4>();
constexpr uint32_t groups = choices ? 1 : (slots + 3) / 4;
inline uint32_t face(uint32_t j) { return 1024 * (j / 16) + 32 * (j % 16); }
}

void kernel_main() {
    const auto src = TensorAccessor(layout, get_arg_val<uint32_t>(1), 2048);
    const auto dst = TensorAccessor(layout, get_arg_val<uint32_t>(2), 2048);
    const uint32_t buf = get_write_ptr(0);
    for (uint32_t t = get_arg_val<uint32_t>(0); t < groups * 96; t += workers) {
        const uint32_t head = (t / 4) % 24;
        const uint32_t col = t % 4 + 4 * (folded ? head / 3 : head);
        const uint32_t shift = folded ? head % 3 * 8 : 0;
        constexpr uint32_t stride = folded ? 32 : 96;
        if constexpr (!choices) {
            for (uint32_t block = 0; block < 4; ++block) {
                // Eight consecutive rows of a face are contiguous. Fill any
                // unused physical rows with a valid block from the same job.
                const uint32_t base = t / 96 * 4;
                const uint32_t slot = base + block < slots ? base + block : base;
                const auto address = src.get_noc_addr(slot * stride + col, face(shift));
                const uint32_t dest = buf + face(block * 8);
                noc_async_read(address, dest, 256);
                noc_async_read(address + 512, dest + 512, 256);
            }
            noc_async_read_barrier();
        } else {
            // Only the last layer can discard non-prediction positions.
            // Read rows 0/1 or 2/3 as aligned pairs, then keep row 1 or 2.
            constexpr uint32_t count = choices * slots;
            for (uint32_t j = 0; j < count; ++j) {
                const auto address = src.get_noc_addr((j % slots) * stride + col, face(shift + 2 * (j / slots)));
                const uint32_t temp = buf + 2048 + 128 * j;
                noc_async_read(address, temp, 64);
                noc_async_read(address + 512, temp + 64, 64);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            auto* ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
            for (uint32_t j = 0; j < 32; ++j) {
                const uint32_t idx = j < count ? j : 0;
                const uint32_t from = 512 + 32 * idx + (idx < slots ? 8 : 0);
                const uint32_t to = face(j) / 4;
                for (uint32_t k = 0; k < 8; ++k) {
                    ptr[to + k] = ptr[from + k];
                    ptr[to + k + 128] = ptr[from + k + 16];
                }
            }
        }
        noc_async_write(buf, dst.get_noc_addr(t), 2048);
        noc_async_write_barrier();
    }
}
