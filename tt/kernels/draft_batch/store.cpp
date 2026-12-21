// SPDX-License-Identifier: MIT
// Save accepted context K/V and the last confirmed feature. Context rows are
// contiguous by slot on input. The last cache tile is private proposal scratch.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t B = get_compile_time_arg_val(0);
constexpr uint32_t W = get_compile_time_arg_val(1);
constexpr uint32_t CAP = get_compile_time_arg_val(2);
constexpr uint32_t WORKERS = get_compile_time_arg_val(3);
constexpr uint32_t JOBS = 6 * 8 * 4 + 72;
constexpr uint32_t IN_TILES = (B * W + 31) / 32;
constexpr uint32_t OUT_TILES = CAP / 32 + 1;
// A second, shorter stride limits SDPA to a prefix on short requests.
// It has its own proposal scratch and can be retired or reused every step.
constexpr uint32_t PREFIX = get_compile_time_arg_val(4);
constexpr uint32_t COPIES = PREFIX ? 6 : 0;
constexpr uint32_t RING = get_compile_time_arg_val(5);
constexpr uint32_t LOCAL_RING = get_compile_time_arg_val(6);
constexpr uint32_t LOCAL_PITCH = get_compile_time_arg_val(7);
constexpr auto ctl_args = TensorAccessorArgs<8>();
inline uint32_t confirmed(uint32_t position, uint32_t ring) {
    return ring ? (position & (ring - 1)) : position;
}
constexpr auto tile_args = TensorAccessorArgs<ctl_args.next_compile_time_args_offset()>();
inline uint32_t face(uint32_t r) { return (r & 16) * 64 + (r & 15) * 32; }
}  // namespace

void kernel_main() {
    const auto control = TensorAccessor(ctl_args, get_arg_val<uint32_t>(1), 64);
    const uint32_t page = get_write_ptr(0), tile = page + 64;
    const uint32_t first_slot = get_arg_val<uint32_t>(16 + COPIES);
    const auto* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
    for (uint32_t job = get_arg_val<uint32_t>(0); job < B * JOBS; job += WORKERS) {
        const uint32_t b = job / JOBS, slot = first_slot + b;
        noc_async_read(control.get_noc_addr(b), page, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t base = d[0], keep = d[1];
        if (!keep || keep > W || (!RING && base > CAP - keep)) continue;
        const uint32_t j = job % JOBS;
        const bool last = j >= 192;
        const uint32_t matrix = last ? 6 : (j / 32);
        const auto src = TensorAccessor(tile_args, get_arg_val<uint32_t>(2 + matrix), 2048);
        const auto dst = TensorAccessor(tile_args, get_arg_val<uint32_t>(9 + matrix), 2048);
        const uint32_t head = (j / 4) % 8;
        const uint32_t src_start = last ? j-192 : head * IN_TILES * 4 + j % 4;
        // Blocks zero and two only consume the final 1024 accepted keys.
        // The global block and the absolute rotary positions never change.
        const bool local = LOCAL_RING && !last && (matrix < 2 || matrix >= 4);
        const uint32_t ring = local ? LOCAL_RING : RING;
        const uint32_t pitch_tiles = local ? LOCAL_PITCH / 32 : OUT_TILES;
        const uint32_t short_pitch = local && LOCAL_PITCH < PREFIX ? LOCAL_PITCH : PREFIX;
        const uint32_t dst_start = last ? j-192 : (slot * 8 + head) * pitch_tiles * 4 + j % 4;
        const uint32_t prefix_start = (slot * 8 + head) * (short_pitch / 32) * 4 + j % 4;
        // Use a valid runtime argument also for the last feature, which is
        // shared by both contexts and needs no second write.
        const auto mirror = TensorAccessor(tile_args, get_arg_val<uint32_t>(
            PREFIX && !last ? 16 + matrix : 9 + matrix), 2048);
        const bool duplicate = PREFIX && !last &&
            get_arg_val<uint32_t>(16 + matrix) == get_arg_val<uint32_t>(9 + matrix);
        // A long prompt can wrap several times. Write each physical row at most once.
        uint32_t r = last ? keep - 1 : (local && keep > ring ? keep - ring : 0);
        while (r < keep) {
            const uint32_t row = b * W + r;
            const uint32_t absolute = base + r;
            const uint32_t target = last ? slot : confirmed(absolute, ring);
            const uint32_t stride = last ? 72 : 4;
            const uint32_t src_tile = src_start + row / 32 * stride;
            const uint32_t dst_tile = dst_start + target / 32 * stride;
            if (!last && !(row % 32) && !(target % 32) && r + 32 <= keep) {
                noc_async_read(src.get_noc_addr(src_tile), tile, 2048);
                noc_async_read_barrier();
                noc_async_write(tile, dst.get_noc_addr(dst_tile), 2048);
                if constexpr (PREFIX) {
                    if (!duplicate && absolute + 32 <= PREFIX - 32)
                        noc_async_write(tile, mirror.get_noc_addr(prefix_start + target / 32 * 4), 2048);
                }
                noc_async_write_barrier();
                r += 32;
            } else {
                // A DRAM read requires identical offsets modulo 64 at both ends.
                const uint32_t n = keep - r < 32 ? keep - r : 32;
                for (uint32_t i=0; i<n; ++i) {
                    const uint32_t from = src_start + (row + i) / 32 * stride;
                    noc_async_read(src.get_noc_addr(from, face(row+i)), tile + 128*i + ((row+i)&1)*32, 32);
                    noc_async_read(src.get_noc_addr(from, face(row+i)+512), tile + 128*i + ((row+i)&1)*32 + 64, 32);
                }
                noc_async_read_barrier();
                for (uint32_t i=0; i<n; ++i) {
                    // One accepted block can straddle the ring seam.
                    const uint32_t dest = last ? slot : confirmed(absolute + i, ring);
                    const uint32_t to = dst_start + dest / 32 * stride;
                    noc_async_write(tile + 128*i + ((row+i)&1)*32, dst.get_noc_addr(to, face(target+i)), 32);
                    noc_async_write(tile + 128*i + ((row+i)&1)*32 + 64, dst.get_noc_addr(to, face(target+i)+512), 32);
                    if constexpr (PREFIX) {
                        if (!last && !duplicate && absolute + i < PREFIX - 32) {
                            const uint32_t copy_to = prefix_start + (dest/32)*4;
                            const uint32_t bytes = tile + 128*i + ((row+i)&1)*32;
                            noc_async_write(bytes, mirror.get_noc_addr(copy_to, face(target+i)), 32);
                            noc_async_write(bytes+64, mirror.get_noc_addr(copy_to, face(target+i)+512), 32);
                        }
                    }
                }
                noc_async_write_barrier();
                r += n;
            }
        }
    }
}
