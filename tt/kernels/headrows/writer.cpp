// SPDX-License-Identifier: MIT
//
// headrows writer: the result tiles are already the tile layout of the [1,1,H,hd] output tensor, so this writes
// the valid rows of each tile and nothing else. Rows H..31 of the output keep whatever the buffer held.
//
// Written against tt-metal main 4e703b1, from tt-metal's own headers only.
//
// Compile-time args: 0 cb_out, 1 H, 2 hd, 3 bytes per element of the output (4 float32, 2 bfloat16),
//                    then TensorAccessorArgs(out); with HEADROWS_CACHE_ROW more, see below
// Runtime args:      0 output address; with HEADROWS_CACHE_ROW 1 cache, 2 position, 3 page table addresses

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t HD = get_compile_time_arg_val(2);
    constexpr uint32_t ELEM_BYTES = get_compile_time_arg_val(3);
    constexpr auto out_args = TensorAccessorArgs<4>();

    constexpr uint32_t ROW_BYTES = 16 * ELEM_BYTES;
    constexpr uint32_t FACE_BYTES = 16 * ROW_BYTES;
    constexpr uint32_t TILE_BYTES = 4 * FACE_BYTES;
    constexpr uint32_t N_T = (HD + 31) / 32;
    constexpr uint32_t UPPER_BYTES = (H < 16 ? H : 16) * ROW_BYTES;
    constexpr uint32_t LOWER_BYTES = (H > 16 ? H - 16 : 0) * ROW_BYTES;
    // HEADROWS_ROW0=r: this program's rows 0..H-1 are rows r.. of the output (see reader.cpp)
#ifdef HEADROWS_ROW0
    constexpr uint32_t ROW0 = HEADROWS_ROW0;
#else
    constexpr uint32_t ROW0 = 0;
#endif
    static_assert(ROW0 == 0 || (ROW0 % 16) + H <= 16, "headrows: a part of the heads must lie in one half of the tile");
    constexpr uint32_t FAR_FACE = 2 * (ROW0 / 16) * FACE_BYTES + (ROW0 % 16) * ROW_BYTES;
    // HEADROWS_DENSE (reader.cpp): the result is one tile, row 8t + h = columns 32t .. 32t+31 of head h; tile t's
    // rows of the output start at dense_row0(t) (left face) and FACE_BYTES on (right face).
#ifdef HEADROWS_DENSE
    static_assert(H == 8 && HD == 128, "headrows: dense tiles hold 8 heads of 128");
    constexpr uint32_t N_L1 = 1;
    auto dense_row0 = [](uint32_t t) { return 2 * (t / 2) * FACE_BYTES + 8 * (t % 2) * ROW_BYTES; };
#else
    constexpr uint32_t N_L1 = N_T;
    auto dense_row0 = [](uint32_t t) { return t * TILE_BYTES; };
#endif

    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0));

#ifdef HEADROWS_CACHE_ROW
    // The K or V rows of this token also go into the sliding ring's paged cache [pages, H, BLOCK, HD] (bf16 tiles),
    // at the page the page table names for the position and that position's row of the page: what
    // paged_fused_update_cache wrote in a program of its own. Compile-time args after the output's accessor:
    // scratch CB, BLOCK, bytes of the page table read, then TensorAccessorArgs: cache, position, page table.
    // Runtime args 1 to 3: their addresses. The position and the page table are the decode trace's inputs.
    // Bytes of the page table read 0: the table is long (a full-attention cache), so only the 64-byte piece that
    // holds the position's entry is read.
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(out_args.next_compile_time_args_offset());
    constexpr uint32_t BLOCK = get_compile_time_arg_val(out_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t TABLE_BYTES = get_compile_time_arg_val(out_args.next_compile_time_args_offset() + 2);
    constexpr auto cache_args = TensorAccessorArgs<out_args.next_compile_time_args_offset() + 3>();
    constexpr auto pos_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    static_assert(ELEM_BYTES == 2 && ROW0 == 0 && H <= 16 && HD % 32 == 0 && BLOCK % 32 == 0,
                  "headrows: the cache row needs bf16 rows of whole tiles, all heads in the upper faces");
    const auto cache = TensorAccessor(cache_args, get_arg_val<uint32_t>(1), TILE_BYTES);
    const auto position = TensorAccessor(pos_args, get_arg_val<uint32_t>(2));
    const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(3));
    cb_reserve_back(cb_scratch, 1);
    const uint32_t scratch = get_write_ptr(cb_scratch);
    noc_async_read(position.get_noc_addr(0), scratch, 4);
    if constexpr (TABLE_BYTES != 0) {
        noc_async_read(table.get_noc_addr(0), scratch + 64, TABLE_BYTES);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    uint32_t entry = pos / BLOCK;
    if constexpr (TABLE_BYTES == 0) {
        noc_async_read(table.get_noc_addr(0, (entry * 4) & ~63u), scratch + 64, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        entry &= 15;
    }
    const uint32_t page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 64)[entry];
    const uint32_t row = pos % BLOCK;
    const uint32_t first_tile = ((page * H) * (BLOCK / 32) + row / 32) * N_T;
    const uint32_t face_row = ((row % 32) / 16) * 2 * FACE_BYTES + (row % 16) * ROW_BYTES;
#endif

    cb_wait_front(cb_out, N_L1);
    const uint32_t src = get_read_ptr(cb_out);
    for (uint32_t i = 0; i < N_T; ++i) {
        const uint32_t base = src + dense_row0(i);
        noc_async_write(base, out.get_noc_addr(i, FAR_FACE), UPPER_BYTES);
        noc_async_write(base + FACE_BYTES, out.get_noc_addr(i, FAR_FACE + FACE_BYTES), UPPER_BYTES);
        if (LOWER_BYTES != 0) {
            noc_async_write(base + 2 * FACE_BYTES, out.get_noc_addr(i, 2 * FACE_BYTES), LOWER_BYTES);
            noc_async_write(base + 3 * FACE_BYTES, out.get_noc_addr(i, 3 * FACE_BYTES), LOWER_BYTES);
        }
#ifdef HEADROWS_CACHE_ROW
        // Head g of this output tile is row g of faces 0 and 1 (from base on); in the cache it is row `row` of head
        // g's block.
        for (uint32_t g = 0; g < H; ++g) {
            const uint32_t tile = first_tile + g * (BLOCK / 32) * N_T + i;
            noc_async_write(base + g * ROW_BYTES, cache.get_noc_addr(tile, face_row), ROW_BYTES);
            noc_async_write(base + FACE_BYTES + g * ROW_BYTES, cache.get_noc_addr(tile, face_row + FACE_BYTES), ROW_BYTES);
        }
#endif
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, N_L1);
}
