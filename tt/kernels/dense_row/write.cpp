// SPDX-License-Identifier: MIT
//
// Compile-time arg 3 (rows): activation rows read from x (rows 0..rows-1 of each tile; at most 16) and output rows
// written. Define ROW_OUTPUTS: row r of the result goes to row 0 of its own output tensor, whose address is runtime
// arg 4 + r (all laid out like the output accessor). In paired mode arg 1
// is a second input row group that occupies the two lower faces.
// Its output list immediately follows the first one. Not with STAMPS.
#include "api/dataflow/dataflow_api.h"
#include "../projection_row.hpp"

void kernel_main() {
    constexpr uint32_t kt = get_compile_time_arg_val(0), strip = get_compile_time_arg_val(1);
    constexpr uint32_t banks = get_compile_time_arg_val(2), rows = get_compile_time_arg_val(3);
    constexpr auto xa = TensorAccessorArgs<4>();
    constexpr auto ya = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xa, get_arg_val<uint32_t>(0), 2048);
    static_assert(rows >= 1 && rows <= 16, "dense row: 1 to 16 activation rows");
#ifndef ROW_OUTPUTS
    const auto out = TensorAccessor(ya, get_arg_val<uint32_t>(1), 4096);
#endif
    const uint32_t col = get_arg_val<uint32_t>(2), live = get_arg_val<uint32_t>(3);
#if defined(ROW_OUTPUTS) && defined(STAMPS)
#error "dense row: per-row outputs and stamps exclude each other"
#endif
#ifdef STAMPS
    // Optional kernel instrumentation: wall-clock cycles at kernel start, activation row in its buffer,
    // output tiles ready, output written. One 64-byte record per kernel in a uint32 row-major tensor.
    constexpr auto sa = TensorAccessorArgs<ya.next_compile_time_args_offset()>();
    const auto stamps = TensorAccessor(sa, get_arg_val<uint32_t>(4), 64);
    uint32_t stamp[4] = {get_timestamp_32b(), 0, 0, 0};
#endif
    cb_reserve_back(0, kt);
    const uint32_t dst = get_write_ptr(0);
    // DRAM and peer destinations still use their original tensor specs.
    // These strides describe only CB 0 and CB 2 in this program.
    constexpr uint32_t tile_x = get_tile_size(0);
    constexpr uint32_t tile_y = get_tile_size(2);
#if defined(INKLING_FLAT_M) && defined(SECOND_ROWS)
#error "two input panels require 32-row tiles"
#endif
#ifdef INKLING_FLAT_M
    constexpr uint32_t face_x = tile_x / 2;
    constexpr uint32_t face_y = tile_y / 2;
    static_assert(tile_x == INKLING_FLAT_M * 64 && tile_y == INKLING_FLAT_M * 128);
    static_assert(rows <= INKLING_FLAT_M);
#else
    constexpr uint32_t face_x = 512;
    constexpr uint32_t face_y = 1024;
#endif
    constexpr uint32_t input_bytes = ((rows+1)/2)*64;
#ifdef DENSE_FAN
    const uint32_t rank = get_arg_val<uint32_t>(DENSE_FAN);
    const uint32_t count = get_arg_val<uint32_t>(DENSE_FAN + 1);
    const uint32_t lo = rank * kt / count, hi = (rank + 1) * kt / count;
#else
    constexpr uint32_t lo = 0, hi = kt;
#endif
    for (uint32_t k = lo; k < hi; ++k) {
        noc_async_read(x.get_noc_addr(k), dst+tile_x*k, input_bytes);
        noc_async_read(x.get_noc_addr(k,512), dst+tile_x*k+face_x, input_bytes);
    }
#ifdef SECOND_ROWS
    static_assert(SECOND_ROWS > 0 && SECOND_ROWS <= 16);
    const auto second = TensorAccessor(xa, get_arg_val<uint32_t>(1), 2048);
    constexpr uint32_t second_bytes = ((SECOND_ROWS+1)/2)*64;
    for (uint32_t k = lo; k < hi; ++k) {
        noc_async_read(second.get_noc_addr(k), dst+tile_x*k+1024, second_bytes);
        noc_async_read(second.get_noc_addr(k,512), dst+tile_x*k+1536, second_bytes);
    }
#endif
    noc_async_read_barrier();
#ifdef DENSE_FAN
    // This is the only activation in CB0. Each worker owns a disjoint K
    // interval, assembled on the NoC opposite its weight reader.
    const uint32_t signal = get_semaphore(0);
    auto peer = [&](uint32_t step, uint32_t address) {
        const uint32_t xy = get_arg_val<uint32_t>(DENSE_FAN + 2 + (rank + step) % count);
        return get_noc_addr(xy & 65535u, xy >> 16, address);
    };
    if (lo < hi) {
        const uint32_t start = dst + lo * tile_x;
        for (uint32_t i=1; i<count; ++i) {
            noc_async_write(start, peer(i, start), (hi-lo)*tile_x);
        }
        noc_async_write_barrier();
    }
    for (uint32_t i=1; i<count; ++i) noc_semaphore_inc(peer(i, signal), 1);
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(signal);
    noc_semaphore_wait(ready, count-1);
    noc_semaphore_set(ready, 0);
    noc_async_atomic_barrier();
#endif
#ifdef STAMPS
    stamp[1] = get_timestamp_32b();
#endif
    cb_push_back(0,kt);
    cb_wait_front(2,strip);
#ifdef STAMPS
    stamp[2] = get_timestamp_32b();
#endif
    const uint32_t src = get_read_ptr(2);
#ifdef ROW_OUTPUTS
#ifdef SECOND_ROWS
    constexpr uint32_t total = rows + SECOND_ROWS;
#else
    constexpr uint32_t total = rows;
#endif
    for (uint32_t r = 0; r < total; ++r) {
        const uint32_t offset = r < rows ? r*64 : 2048 + (r-rows)*64;
        const auto own = TensorAccessor(ya, get_arg_val<uint32_t>(4 + r));
        for (uint32_t j = 0; j < live; ++j) {
            noc_async_write(src+j*tile_y+offset, own.get_noc_addr(col+j*banks), 64);
            noc_async_write(src+j*tile_y+face_y+offset, own.get_noc_addr(col+j*banks, projection_face_bytes(ya)), 64);
        }
    }
#else
    for (uint32_t j = 0; j < live; ++j) {
        noc_async_write(src+j*tile_y, out.get_noc_addr(col+j*banks), rows*64);
        noc_async_write(src+j*tile_y+face_y, out.get_noc_addr(col+j*banks,1024), rows*64);
    }
#endif
    noc_async_write_barrier();
    cb_pop_front(2,strip);
#ifdef STAMPS
    stamp[3] = get_timestamp_32b();
    cb_reserve_back(3, 1);
    auto* record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(3));
    for (uint32_t i = 0; i < 16; ++i) {
        record[i] = i < 4 ? stamp[i] : 0;
    }
    noc_async_write(get_write_ptr(3), stamps.get_noc_addr(get_arg_val<uint32_t>(5)), 64);
    noc_async_write_barrier();
#endif
}
