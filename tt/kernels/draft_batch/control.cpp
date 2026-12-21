// SPDX-License-Identifier: MIT
// One 16-word control page per live sequence. Slots keep independent positions
// and accepted lengths. Pack rows in sequence order for the shared linears.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t B = get_compile_time_arg_val(0);
constexpr uint32_t W = get_compile_time_arg_val(1);
constexpr uint32_t CAP = get_compile_time_arg_val(2);
constexpr uint32_t WINDOW = get_compile_time_arg_val(3);
constexpr uint32_t WORKERS = get_compile_time_arg_val(4);
constexpr uint32_t MASK = CAP / 32 + 1;
constexpr uint32_t RING = get_compile_time_arg_val(5);
constexpr uint32_t LOCAL_RING = get_compile_time_arg_val(6);
constexpr uint32_t LOCAL_MASK = get_compile_time_arg_val(7) / 32;
constexpr bool PAGED = get_compile_time_arg_val(8) != 0;
constexpr auto ctl_args = TensorAccessorArgs<9>();
constexpr auto table_args = TensorAccessorArgs<ctl_args.next_compile_time_args_offset()>();
constexpr auto rot_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
constexpr auto mask_args = TensorAccessorArgs<rot_args.next_compile_time_args_offset()>();
constexpr auto id_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
constexpr uint32_t CT = (B * W + 31) / 32;
constexpr uint32_t QT = (B * 8 + 31) / 32;

inline uint32_t invalid(uint32_t p, uint32_t lower, uint32_t end, uint32_t cap, uint32_t ring) {
    // The final tile contains exactly eight noncausal draft rows. K chunk
    // alignment can leave a gap between the confirmed history and that tile.
    if (p >= cap) return p < cap + 8 ? 0u : 0xf149u;
    if (ring) {
        if (p >= ring) return 0xf149u;
        // Distance from the most recent token in a power-of-two ring.
        // The local mask can wrap earlier than the global prefix.
        const uint32_t age = (end - 1 - p) & (ring - 1);
        return age < end - lower ? 0u : 0xf149u;
    }
    return p >= lower && p < end ? 0u : 0xf149u;
}
}  // namespace

void kernel_main() {
    const uint32_t worker = get_arg_val<uint32_t>(0);
    const auto control = TensorAccessor(ctl_args, get_arg_val<uint32_t>(1), 64);
    const uint32_t page = get_write_ptr(0);
    const uint32_t tile = page + B * 64;
    for (uint32_t i = 0; i < B; ++i) noc_async_read(control.get_noc_addr(i), page + i * 64, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
    if (!worker) {
        const auto anchor = TensorAccessor(id_args, get_arg_val<uint32_t>(9), B * 4);
        for (uint32_t b = 0; b < B; ++b) reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile)[b] = d[b*16 + 2];
        noc_async_write(tile, anchor.get_noc_addr(0), 4 * B);
        noc_async_write_barrier();
    }
    constexpr uint32_t angles = (CT + QT) * 8;
    for (uint32_t job = worker; job < angles + (MASK + LOCAL_MASK) * B; job += WORKERS) {
        if (job < angles) {
            const bool query = job >= CT * 8;
            const uint32_t idx = query ? job - CT * 8 : job;
            const uint32_t pair = idx % 2;
            const uint32_t col = (idx / 2) % 4;
            const uint32_t rows = query ? 8 : W;
            const auto dst = TensorAccessor(rot_args, get_arg_val<uint32_t>((query ? 5 : 3) + pair), 4096);
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t i = idx / 8 * 32 + r;
                const uint32_t b = i < rows * B ? i / rows : 0;
                // Subtract the page base only for this lookup. Masks and cache
                // writes below still use the real, absolute token position.
                const uint32_t base = PAGED ? d[16*b + 3] : 0u;
                // Slot 0 and the unpaged layout use argument 2. Additional
                // slots follow the shared anchor output (argument 9).
                const uint32_t index = PAGED && b != 0 ? 9 + b : 2;
                const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(index), 1024);
                const uint32_t pos = d[16*b] - base + (query ? d[16*b + 1] : 0) + i % rows;
                const uint32_t row = tile + (r & 16) * 128 + (r & 15) * 64;
                const uint32_t off = pair * 512 + col * 128;
                noc_async_read(table.get_noc_addr(pos, off), row, 64);
                noc_async_read(table.get_noc_addr(pos, off + 64), row + 1024, 64);
            }
            noc_async_read_barrier();
            noc_async_write(tile, dst.get_noc_addr(idx / 2), 4096);
        } else {
            const uint32_t local = job - angles >= B * MASK;
            const uint32_t t = job - angles - local * (B * MASK);
            const uint32_t b = local ? t / LOCAL_MASK : t / MASK;
            const uint32_t cols = local ? LOCAL_MASK : MASK;
            const uint32_t cap = (cols - 1) * 32;
            const uint32_t ring = local && LOCAL_RING ? LOCAL_RING : RING;
            const uint32_t end = d[b * 16] + d[b * 16 + 1];
            const uint32_t lo = local && end > WINDOW ? end - WINDOW : 0;
            const auto dst = TensorAccessor(mask_args, get_arg_val<uint32_t>(7 + local), 2048);
            auto* mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
            for (uint32_t half = 0; half < 2; ++half) {
                uint32_t values[8];
                for (uint32_t i = 0; i < 8; ++i) {
                    const uint32_t p = (t - b * cols) * 32 + half * 16 + 2 * i;
                    values[i] = invalid(p, lo, end, cap, ring) | (invalid(p + 1, lo, end, cap, ring) << 16);
                }
                for (uint32_t i = 0; i < 128; ++i) {
                    mask[128 * half + i] = values[i % 8];
                    mask[256 + 128 * half + i] = values[i % 8];
                }
            }
            noc_async_write(tile, dst.get_noc_addr(t), 2048);
        }
        noc_async_write_barrier();
    }
}
