// SPDX-License-Identifier: MIT
// A worker owns entire columns of a head, so acceptance across a tile boundary
// never requires a read-modify-write of a cache tile. Copy just the committed rows.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t ROWS = get_compile_time_arg_val(0);
constexpr uint32_t CAPACITY = get_compile_time_arg_val(1);
constexpr uint32_t WORKERS = get_compile_time_arg_val(2);
constexpr uint32_t KV_JOBS = 6 * 8 * 4;
constexpr auto control_args = TensorAccessorArgs<3>();
constexpr auto tile_args = TensorAccessorArgs<control_args.next_compile_time_args_offset()>();

inline uint32_t face_offset(uint32_t row) { return ((row & 16) * 64) + ((row & 15) * 32); }
}  // namespace

void kernel_main() {
    const auto control = TensorAccessor(control_args, get_arg_val<uint32_t>(1), 64);
    const uint32_t page = get_write_ptr(0);
    const uint32_t tile = page + 64;
    noc_async_read(control.get_noc_addr(0), page, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto* descriptor = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
    const uint32_t base = descriptor[0], keep = descriptor[1];
    if (!keep || keep > ROWS || base > CAPACITY - keep) {
        return;
    }
    for (uint32_t job = get_arg_val<uint32_t>(0); job < KV_JOBS + 72; job += WORKERS) {
        const bool last = job >= KV_JOBS;
        const uint32_t matrix = last ? 6 : (job / 32);
        const auto src = TensorAccessor(tile_args, get_arg_val<uint32_t>(2 + matrix), 2048);
        const auto dst = TensorAccessor(tile_args, get_arg_val<uint32_t>(9 + matrix), 2048);
        const uint32_t head = (job / 4) % 8;
        const uint32_t src_base = last ? job - KV_JOBS : head * ((ROWS + 31) / 32) * 4 + job % 4;
        const uint32_t dst_base = last ? job - KV_JOBS : head * (CAPACITY / 32) * 4 + job % 4;
        const uint32_t first = last ? keep - 1 : 0;
        for (uint32_t i = first / 32; i < (keep + 31) / 32; ++i) {
            noc_async_read(src.get_noc_addr(src_base + i * (last ? 72 : 4)), tile, 2048);
            noc_async_read_barrier();
            if (!last && (base % 32) == 0 && (i + 1) * 32 <= keep) {
                noc_async_write(tile, dst.get_noc_addr(dst_base + (base / 32 + i) * 4), 2048);
            } else {
                for (uint32_t r = last ? first : 32 * i; r < keep && r < 32 * (i + 1); ++r) {
                    const uint32_t pos = last ? 0 : base + r;
                    const uint32_t target = dst_base + (pos / 32) * 4;
                    const uint32_t in = tile + face_offset(r);
                    const uint32_t out = face_offset(pos);
                    noc_async_write(in, dst.get_noc_addr(target, out), 32);
                    noc_async_write(in + 512, dst.get_noc_addr(target, out + 512), 32);
                }
            }
            noc_async_write_barrier();
        }
    }
}
