// SPDX-License-Identifier: Apache-2.0
//
// sinkcol: the per-head attention sinks of one decode step, from a projection row to the [N,1] column tensor the
// attention op reads, as ONE data-movement kernel. No compute kernel is launched.
//
//   out[h, 0] = bf16( x[32 * x_tile + h] * scale )          h = 0..N-1
//
//   x    [1,1,1,W] float32 tile layout: the N values sit in row 0 of tile x_tile, columns 0..N-1
//        (the sink part of the Q bundle, or a [1,1,1,N] sink projection with x_tile = 0)
//   out  [N,1] bfloat16 tile layout: one tile, value h in tile row h, column 0. Written in place.
//
// This replaces: slice (or its own matmul output) -> mul by 1/scale with a bfloat16 result -> reshape -> assign.
//
// Tile layout: four 16x16 faces, row-major inside a face. Row 0 of a float32 tile is 64 bytes at offset 0 (columns
// 0..15, face 0) and 64 bytes at offset 1024 (columns 16..31, face 1). Column 0 of a bfloat16 tile is the first
// element of every 32-byte face row: rows 0..15 in face 0 (offset 0), rows 16..31 in face 2 (offset 1024).
// Only those two faces of `out` are written, each as one 512-byte transfer with zeros in columns 1..15. Faces 1
// and 3 (columns 16..31) keep what the tensor was created with.
//
// The multiply and the rounding are integer code (scale_bf16.h), round to nearest even.
//
// Design references and upstream attribution are recorded in ../SOURCE_NOTES.md.
//
// Compile-time args: 0 scratch cb for the row (float32 page), 1 scratch cb for the column faces (bfloat16 page),
//                    2 N (1..32), 3 bits of the float32 scale, then TensorAccessorArgs: x, out
// Runtime args:      0 x address, 1 out address, 2 x_tile

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "../projection_row.hpp"
#include "scale_bf16.h"

namespace {
constexpr uint32_t CB_ROW = get_compile_time_arg_val(0);
constexpr uint32_t CB_COL = get_compile_time_arg_val(1);
constexpr uint32_t N = get_compile_time_arg_val(2);
constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(3);
constexpr auto x_args = TensorAccessorArgs<4>();
constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

constexpr uint32_t F32_ROW_BYTES = 16 * 4;       // one face row of a float32 tile
constexpr uint32_t F32_FACE_BYTES = projection_face_bytes(x_args);
constexpr uint32_t BF16_FACE_BYTES = 16 * 16 * 2;
constexpr uint32_t BF16_FACE_WORDS = BF16_FACE_BYTES / 4;
static_assert(N >= 1 && N <= 32, "sinkcol: 1 to 32 values");
}  // namespace

void kernel_main() {
    const uint32_t x_tile = get_arg_val<uint32_t>(2);

    // Scratch memory: one page of each buffer, used by this kernel only (nothing consumes these buffers).
    cb_reserve_back(CB_ROW, 1);
    cb_reserve_back(CB_COL, 1);
    const uint32_t row = get_write_ptr(CB_ROW);
    const uint32_t col = get_write_ptr(CB_COL);

    auto run = [&](uint32_t input, uint32_t output) {
        const auto x = TensorAccessor(x_args, input);
        const auto out = TensorAccessor(out_args, output);
        noc_async_read(x.get_noc_addr(x_tile, 0), row, F32_ROW_BYTES);                                   // columns 0..15
        if (N > 16) {
            noc_async_read(x.get_noc_addr(x_tile, F32_FACE_BYTES), row + F32_ROW_BYTES, F32_ROW_BYTES);  // columns 16..31
        }
        noc_async_read_barrier();

        // Face images: `col` holds face 0 (rows 0..15), `col + BF16_FACE_BYTES` face 2 (rows 16..31).
        constexpr uint32_t n_faces = N > 16 ? 2 : 1;
        volatile uint32_t* const zero = reinterpret_cast<volatile uint32_t*>(col);
        for (uint32_t i = 0; i < n_faces * BF16_FACE_WORDS; ++i) {
            zero[i] = 0;
        }
        const volatile uint32_t* const src = reinterpret_cast<const volatile uint32_t*>(row);
        volatile uint16_t* const dst = reinterpret_cast<volatile uint16_t*>(col);
        for (uint32_t h = 0; h < N; ++h) {
            // element (row h & 15, column 0) of face image h >> 4: 16 bfloat16 values per face row
            dst[(h >> 4) * (BF16_FACE_BYTES / 2) + (h & 15) * 16] = sinkcol::to_bf16(sinkcol::mul_f32(src[h], SCALE_BITS));
        }

        noc_async_write(col, out.get_noc_addr(0, 0), BF16_FACE_BYTES);                                   // face 0
        if (N > 16) {
            noc_async_write(col + BF16_FACE_BYTES, out.get_noc_addr(0, 2 * BF16_FACE_BYTES), BF16_FACE_BYTES);  // face 2
        }
        noc_async_write_barrier();
    };
    run(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1));
#ifdef SINK_PAIR
    // Reuse the same two scratch pages after the first write has drained.
    if (get_arg_val<uint32_t>(3)) run(get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5));
#endif
}
