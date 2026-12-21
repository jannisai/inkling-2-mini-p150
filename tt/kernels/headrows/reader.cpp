// SPDX-License-Identifier: MIT
//
// headrows reader: brings one projection output row and its per-head constants into "head rows" tiles, and
// advances the short-conv state.
//
// Head-rows layout: the row of H*hd values is treated as an [H, hd] matrix, head h on tile row h. That is exactly
// the tile layout of a [1,1,H,hd] tensor: ceil(hd/32) tiles side by side, rows 0..H-1 valid. In that layout a
// per-head reduction is a row reduction and the result is already the [1,1,H,hd] tensor the cache/attention ops
// want, so the output needs no scatter.
//
//   x        [1,1,1,H*hd] float32   gathered: each 64-byte piece (16 values) goes to its head's tile row
//   w        [1,1,H,hd]   float32   already head-rows: plain reads of the valid rows          (HEADROWS_HAS_W)
//   state    [1,n,H,hd]   float32   already head-rows, slot 0 = previous token                (HEADROWS_HAS_STATE)
//   w_state  [1,n,H,hd]   float32   taps for the state slots                                  (HEADROWS_HAS_STATE)
//
// Only the valid rows of every tile are moved: per tile, rows 0..min(H,16)-1 of the two upper faces and, for
// H > 16, rows 0..H-17 of the two lower faces. Each of those is one contiguous transfer.
//
// State update, done here because this kernel holds the old state in L1: after all reads have landed,
// slot j <- old slot j-1 (j = n-1..1) and slot 0 <- x. The compute kernel only reads these buffers.
//
// Written against tt-metal main 4e703b1, from tt-metal's own headers only.
//
// Dense tiles (HEADROWS_DENSE, 8 heads of 128): the four head-rows tiles hold 8 valid rows each, so the compute
// kernel would spend three quarters of its work on empty rows. In this mode every [8, 128] matrix (x, w, each state
// slot) is ONE tile in L1: row 8t + h holds columns 32t .. 32t+31 of head h. Tile t's 8 valid rows of a head-rows
// tensor are then rows 8t .. 8t+7 of that tile: face 2*(t/2) (and the face beside it), from row 8*(t%2) on, still
// one contiguous transfer per face. Only the L1 layout changes; the tensors in DRAM keep the head-rows layout.
//
// Position scale (HEADROWS_TAU): the full-attention layers multiply the clipped Q and relative heads by
// tau(position) = 1 + alpha * log(max((position + 1) / n_floor, 1)). The host computes tau for every position of
// the cache once, as float32 (headrows.tau_table: 16 values per 64-byte page); this kernel reads the decode
// position, then that position's page of the table, and writes the value into column 0 of every row of one
// float32 tile (cb_tau). The compute kernel multiplies the per-head scales by it. Only column 0 of rows 0..H-1
// is read from that tile; face 1 (columns 16..31 of rows 0..15) serves as the landing place of the two reads.
//
// Compile-time args: 0 cb_x, 1 cb_w, 2 cb_state, 3 cb_wstate, 4 H, 5 hd, 6 n_state,
//                    then TensorAccessorArgs: x [, w] [, state, w_state];
//                    with HEADROWS_TAU then cb_tau, positions in the table, TensorAccessorArgs: table, position
// Runtime args:      0 x address, 1 w address, 2 state address, 3 w_state address (unused ones are 0),
//                    4 first tile of the row inside x (0 unless x is a wider row that holds several projections;
//                      a runtime arg, so every offset shares one kernel binary);
//                    with HEADROWS_TAU 5 table address, 6 position address
//                    with HEADROWS_CHAIN 5 depth, 6 number of later rows, 7.. up to seven (x,y) pairs

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "../projection_row.hpp"

namespace {
constexpr uint32_t ROW_BYTES = 16 * sizeof(float);  // one face row
constexpr uint32_t FACE_BYTES = 16 * ROW_BYTES;
constexpr uint32_t TILE_BYTES = 4 * FACE_BYTES;

constexpr uint32_t H = get_compile_time_arg_val(4);
constexpr uint32_t HD = get_compile_time_arg_val(5);
constexpr uint32_t N_STATE = get_compile_time_arg_val(6);
constexpr uint32_t N_T = (HD + 31) / 32;                        // tiles per [H, hd] matrix
constexpr uint32_t UPPER_BYTES = (H < 16 ? H : 16) * ROW_BYTES;  // valid bytes in faces 0 and 1
constexpr uint32_t LOWER_BYTES = (H > 16 ? H - 16 : 0) * ROW_BYTES;  // valid bytes in faces 2 and 3
static_assert(H >= 1 && H <= 32 && HD % 16 == 0 && HD >= 16 && HD <= 128, "headrows: unsupported H or hd");
// Define HEADROWS_ROW0=r: this program handles heads r .. r+H-1 of tensors with more heads (a part of the query
// heads; see headrows.py, rows=). Its own tiles hold them on rows 0..H-1, the full [1,1,*,hd] tensors (w, state,
// output) on rows r.., which must lie in one half of the tile (rows 0..15 or 16..31).
#ifdef HEADROWS_ROW0
constexpr uint32_t ROW0 = HEADROWS_ROW0;
#else
constexpr uint32_t ROW0 = 0;
#endif
static_assert(ROW0 == 0 || (ROW0 % 16) + H <= 16, "headrows: a part of the heads must lie in one half of the tile");
constexpr uint32_t FAR_FACE = 2 * (ROW0 / 16) * FACE_BYTES + (ROW0 % 16) * ROW_BYTES;  // where row 0 lies in the full tensor
#ifdef HEADROWS_DENSE
static_assert(H == 8 && HD == 128, "headrows: dense tiles hold 8 heads of 128");
constexpr uint32_t N_L1 = 1;                                    // tiles per [H, hd] matrix in L1
// where tile t's row 0 of the head-rows layout lies in the dense tile (left face; the right one is FACE_BYTES on)
inline constexpr uint32_t dense_row0(uint32_t t) { return 2 * (t / 2) * FACE_BYTES + 8 * (t % 2) * ROW_BYTES; }
#else
constexpr uint32_t N_L1 = N_T;
inline constexpr uint32_t dense_row0(uint32_t t) { return t * TILE_BYTES; }
#endif

// Reads the valid rows of `n_tiles` tiles of `t`, starting at page `first_page`, to the same offsets at `dst`
// (dense tiles: each group of N_T tiles into one tile).
template <typename Accessor>
inline void read_valid_rows(const Accessor& t, uint32_t first_page, uint32_t n_tiles, uint32_t dst) {
    for (uint32_t i = 0; i < n_tiles; ++i) {
        const uint32_t base = dst + (i / N_T) * N_L1 * TILE_BYTES + dense_row0(i % N_T);
        noc_async_read(t.get_noc_addr(first_page + i, FAR_FACE), base, UPPER_BYTES);
        noc_async_read(t.get_noc_addr(first_page + i, FAR_FACE + FACE_BYTES), base + FACE_BYTES, UPPER_BYTES);
        if (LOWER_BYTES != 0) {
            noc_async_read(t.get_noc_addr(first_page + i, 2 * FACE_BYTES), base + 2 * FACE_BYTES, LOWER_BYTES);
            noc_async_read(t.get_noc_addr(first_page + i, 3 * FACE_BYTES), base + 3 * FACE_BYTES, LOWER_BYTES);
        }
    }
}

template <typename Accessor>
inline void write_valid_rows(const Accessor& t, uint32_t first_page, uint32_t n_tiles, uint32_t src) {
    for (uint32_t i = 0; i < n_tiles; ++i) {
        const uint32_t base = src + (i / N_T) * N_L1 * TILE_BYTES + dense_row0(i % N_T);
        noc_async_write(base, t.get_noc_addr(first_page + i, FAR_FACE), UPPER_BYTES);
        noc_async_write(base + FACE_BYTES, t.get_noc_addr(first_page + i, FAR_FACE + FACE_BYTES), UPPER_BYTES);
        if (LOWER_BYTES != 0) {
            noc_async_write(base + 2 * FACE_BYTES, t.get_noc_addr(first_page + i, 2 * FACE_BYTES), LOWER_BYTES);
            noc_async_write(base + 3 * FACE_BYTES, t.get_noc_addr(first_page + i, 3 * FACE_BYTES), LOWER_BYTES);
        }
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr uint32_t input_face = projection_face_bytes(x_args);
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0));
    const uint32_t x_tile0 = get_arg_val<uint32_t>(4);

    // ---- x: gather the row into head-rows tiles ----
    cb_reserve_back(cb_x, N_L1);
    const uint32_t x_dst = get_write_ptr(cb_x);
    constexpr uint32_t pieces_per_head = HD / 16;
    constexpr uint32_t n_pieces = H * pieces_per_head;
    if (HD % 32 != 0) {
        // The last tile has only 16 valid columns. Its right faces take part in the row sums, so they must be
        // zero on the valid rows.
        const uint32_t last = x_dst + (N_T - 1) * TILE_BYTES;
        for (uint32_t h = 0; h < H; ++h) {
            volatile uint32_t* p =
                reinterpret_cast<volatile uint32_t*>(last + (1 + 2 * (h >> 4)) * FACE_BYTES + (h & 15) * ROW_BYTES);
            for (uint32_t k = 0; k < 16; ++k) {
                p[k] = 0;
            }
        }
    }
    for (uint32_t p = 0; p < n_pieces; ++p) {
        // piece p = values 16p..16p+15 of the row: source tile x_tile0 + p/2, face p%2, face row 0
        const uint32_t h = p / pieces_per_head;
        const uint32_t q = p % pieces_per_head;  // 16-column block inside the head
#ifdef HEADROWS_DENSE
        const uint32_t dst = x_dst + dense_row0(q >> 1) + (q & 1) * FACE_BYTES + h * ROW_BYTES;
#else
        const uint32_t face = (q & 1) + 2 * (h >> 4);
        const uint32_t dst = x_dst + (q >> 1) * TILE_BYTES + face * FACE_BYTES + (h & 15) * ROW_BYTES;
#endif
        noc_async_read(x.get_noc_addr(x_tile0 + (p >> 1), (p & 1) * input_face), dst, ROW_BYTES);
    }

#ifdef HEADROWS_HAS_W
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(1));
    cb_reserve_back(cb_w, N_L1);
    read_valid_rows(w, 0, N_T, get_write_ptr(cb_w));
    constexpr uint32_t after_w = w_args.next_compile_time_args_offset();
#else
    constexpr uint32_t after_w = x_args.next_compile_time_args_offset();
#endif

#ifdef HEADROWS_HAS_STATE
    constexpr uint32_t cb_state = get_compile_time_arg_val(2);
    constexpr uint32_t cb_wstate = get_compile_time_arg_val(3);
    constexpr auto s_args = TensorAccessorArgs<after_w>();
    constexpr auto ws_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    const auto state = TensorAccessor(s_args, get_arg_val<uint32_t>(2));
    const auto w_state = TensorAccessor(ws_args, get_arg_val<uint32_t>(3));
    cb_reserve_back(cb_state, N_STATE * N_L1);
    cb_reserve_back(cb_wstate, N_STATE * N_L1);
    const uint32_t s_dst = get_write_ptr(cb_state);
#ifdef HEADROWS_CHAIN
    // Each worker needs its predecessors in reverse order, followed by the old history.
    // Reserve the prefix for the incoming rows and fetch only the tail from DRAM.
    static_assert(N_STATE == 3 && H == 8 && HD == 128);
    constexpr uint32_t history_bytes = N_L1 * TILE_BYTES;
    const uint32_t depth = get_arg_val<uint32_t>(5);
    const uint32_t followers = get_arg_val<uint32_t>(6);
    if (depth < N_STATE)
        read_valid_rows(state, 0, (N_STATE - depth) * N_T, s_dst + depth * history_bytes);
#else
    read_valid_rows(state, 0, N_STATE * N_T, s_dst);
#endif
    read_valid_rows(w_state, 0, N_STATE * N_T, get_write_ptr(cb_wstate));
#endif

#ifdef HEADROWS_TAU
#ifdef HEADROWS_HAS_STATE
    constexpr uint32_t after_inputs = ws_args.next_compile_time_args_offset();
#else
    constexpr uint32_t after_inputs = after_w;
#endif
    constexpr uint32_t cb_tau = get_compile_time_arg_val(after_inputs);
    constexpr uint32_t N_POS = get_compile_time_arg_val(after_inputs + 1);
    constexpr auto table_args = TensorAccessorArgs<after_inputs + 2>();
    constexpr auto pos_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    static_assert(N_POS >= 1, "headrows: the tau table needs at least one position");
    const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(5));
    const auto position = TensorAccessor(pos_args, get_arg_val<uint32_t>(6));
    cb_reserve_back(cb_tau, 1);
    const uint32_t tau_dst = get_write_ptr(cb_tau);
    const uint32_t landing = tau_dst + FACE_BYTES;  // face 1: never read as a value
    noc_async_read(position.get_noc_addr(0), landing, 4);
#endif

    noc_async_read_barrier();
    cb_push_back(cb_x, N_L1);
#ifdef HEADROWS_HAS_W
    cb_push_back(cb_w, N_L1);
#endif

#ifdef HEADROWS_TAU
    {
        // The compute kernel has its inputs; it needs tau only after the per-head sums.
        invalidate_l1_cache();
        uint32_t pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(landing);
        pos = pos < N_POS ? pos : N_POS - 1;
        noc_async_read(table.get_noc_addr(pos >> 4), landing + 64, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t tau = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(landing + 64)[pos & 15];
        volatile tt_l1_ptr uint32_t* const tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tau_dst);
        for (uint32_t r = 0; r < 16; ++r) {
            tile[r * 16] = tau;        // face 0, row r, column 0
            tile[512 + r * 16] = tau;  // face 2, row 16 + r, column 0
        }
#ifdef HEADROWS_DENSE
        for (uint32_t k = 0; k < 64; ++k) {
            tile[k] = tau;             // face 0, rows 0..3: the two SFPU vectors of the dense per-head scales
        }
#endif
        cb_push_back(cb_tau, 1);
    }
#endif

#ifdef HEADROWS_HAS_STATE
#ifdef HEADROWS_CHAIN
    // All workers of this head kind have identical CB addresses. Once the input reads
    // complete, row i can fill lag j-i-1 of every later row j. Sending the semaphore
    // after the write barrier also protects all old-history reads from the final writer.
    // Archive older inputs in otherwise idle state rows. Every sender
    // owns one slot. All prior readers signal, including those too far
    // back to contribute a live convolution input.
    if (followers >= 4) {
        const uint32_t offset = followers < 6 ? 2*FACE_BYTES : UPPER_BYTES;
        for (uint32_t i=0; i<N_T; ++i) {
            const uint32_t src = x_dst + dense_row0(i);
            const auto dst = state.get_noc_addr(i + N_T*(followers%3), offset);
            noc_async_write(src, dst, UPPER_BYTES);
            noc_async_write(src + FACE_BYTES, dst + FACE_BYTES, UPPER_BYTES);
        }
    }
    for (uint32_t j = 0; j < followers && j < N_STATE; ++j) {
        const uint32_t x = get_arg_val<uint32_t>(7 + 2 * j);
        const uint32_t y = get_arg_val<uint32_t>(8 + 2 * j);
        noc_async_write(x_dst, get_noc_addr(x, y, s_dst + j * history_bytes), history_bytes);
    }
    if (followers) {
        noc_async_write_barrier();
        for (uint32_t j = 0; j < followers; ++j) {
            const uint32_t x = get_arg_val<uint32_t>(7 + 2 * j);
            const uint32_t y = get_arg_val<uint32_t>(8 + 2 * j);
            noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(0)), 1);
        }
        noc_async_atomic_barrier();
    }
    if (depth) {
        auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        noc_semaphore_wait(ready, depth);
        noc_semaphore_set(ready, 0);
    }
#endif
    cb_push_back(cb_state, N_STATE * N_L1);
    cb_push_back(cb_wstate, N_STATE * N_L1);
#ifdef HEADROWS_CHAIN
    if (followers) {
        return;
    }
#endif
    // Advance the state from the copies in L1. The compute kernel reads the same memory and never writes it, and
    // nothing reserves these buffers again in this program, so the data stays valid until the writes are out.
    for (uint32_t j = N_STATE - 1; j >= 1; --j) {
        write_valid_rows(state, j * N_T, N_T, s_dst + (j - 1) * N_L1 * TILE_BYTES);
    }
    write_valid_rows(state, 0, N_T, x_dst);
#ifdef HEADROWS_CHAIN
    // The last query consumes and preserves lag three.
    if (depth >= 3) {
        for (uint32_t i=0; i<N_T; ++i) {
            const uint32_t p = s_dst + 2*history_bytes + dense_row0(i);
            noc_async_write(p, state.get_noc_addr(i,2*FACE_BYTES), UPPER_BYTES);
            noc_async_write(p+FACE_BYTES, state.get_noc_addr(i,3*FACE_BYTES), UPPER_BYTES);
        }
    }
#endif
    noc_async_write_barrier();
#endif
}
