// SPDX-License-Identifier: MIT
// Refresh DSpark's query/key angles, causal context masks and anchor from one start/keep/token page.
// The first eight mask entries beyond the fixed context are the non-causal DSpark block.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t ROWS = get_compile_time_arg_val(0);
constexpr uint32_t CAP = get_compile_time_arg_val(1);
constexpr uint32_t WINDOW = get_compile_time_arg_val(2);
constexpr uint32_t WORKERS = get_compile_time_arg_val(3);
constexpr uint32_t MASK_TILES = CAP / 32 + 1;
constexpr auto ctl_args = TensorAccessorArgs<4>();
constexpr auto table_args = TensorAccessorArgs<ctl_args.next_compile_time_args_offset()>();
constexpr auto rot_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
constexpr auto mask_args = TensorAccessorArgs<rot_args.next_compile_time_args_offset()>();
constexpr auto id_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();

inline uint32_t invalid(uint32_t p, uint32_t lower, uint32_t end) {
    bool valid = (p >= lower && p < end) || (p >= CAP && p < CAP + 8);
    // Finite mask: even a completely empty first attention block has a defined running maximum.
    return valid ? 0u : 0xf149u;
}
}  // namespace

void kernel_main() {
    const uint32_t worker = get_arg_val<uint32_t>(0);
    const auto control = TensorAccessor(ctl_args, get_arg_val<uint32_t>(1), 64);
    const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(2), 1024);
    const uint32_t page = get_write_ptr(0);
    const uint32_t tile = page + 64;
    noc_async_read(control.get_noc_addr(0), page, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto* desc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
    const uint32_t start = desc[0], keep = desc[1];
    if (keep > ROWS || start > CAP - keep) {
        return;
    }
    const uint32_t end = start + keep;
    if (worker == 0) {
        const auto anchor = TensorAccessor(id_args, get_arg_val<uint32_t>(9), 4);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile)[0] = desc[2];
        noc_async_write(tile, anchor.get_noc_addr(0), 4);
        noc_async_write_barrier();
    }
    for (uint32_t job = worker; job < 16 + 2 * MASK_TILES; job += WORKERS) {
        if (job < 16) {
            const uint32_t matrix = job / 4, col = job % 4;
            const auto dst = TensorAccessor(rot_args, get_arg_val<uint32_t>(3 + matrix), 4096);
            const uint32_t base = matrix < 2 ? start : end;
            const uint32_t offset = (matrix % 2) * 512 + col * 128;
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t row = tile + ((r & 16) * 128) + (r % 16) * 64;
                noc_async_read(table.get_noc_addr(base + r, offset), row, 64);
                noc_async_read(table.get_noc_addr(base + r, offset + 64), row + 1024, 64);
            }
            noc_async_read_barrier();
            noc_async_write(tile, dst.get_noc_addr(col), 4096);
        } else {
            const uint32_t local = (job - 16) / MASK_TILES;
            const uint32_t col = (job - 16) % MASK_TILES;
            const uint32_t lo = local && end > WINDOW ? end - WINDOW : 0;
            const auto dst = TensorAccessor(mask_args, get_arg_val<uint32_t>(7 + local), 2048);
            auto* mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
            for (uint32_t half = 0; half < 2; ++half) {
                uint32_t values[8];
                for (uint32_t p = 0; p < 8; ++p) {
                    const uint32_t x = 32 * col + 16 * half + 2 * p;
                    values[p] = invalid(x, lo, end) | (invalid(x + 1, lo, end) << 16);
                }
                for (uint32_t i = 0; i < 128; ++i) {
                    mask[128 * half + i] = values[i % 8];
                    mask[256 + 128 * half + i] = values[i % 8];
                }
            }
            noc_async_write(tile, dst.get_noc_addr(col), 2048);
        }
        noc_async_write_barrier();
    }
}
