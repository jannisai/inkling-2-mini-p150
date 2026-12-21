// SPDX-License-Identifier: MIT
//
// gate_rows reader: worker w (0..35) of gate j, rows 0 .. ROWS-1 (GATE_ROWS, 1 to 32). See gate_rows.py. As
// gate_group's reader, with row r of every operand row tile holding row r's values (faces 0 and 1, face row r):
//
//   CB_X   tiles 8s .. 8s+7 of [unit(h_r) | unit(m_r)] (72 tiles each), s = w % 18
//   CB_WD  the controller's tiles (8s + i, n) of the [4608, 64] matrix, n = w / 18
//   then, while the controller runs:
//   CB_WP  Wf and Wm tiles (k, 2w + t), k, t in 0, 1, in the order f(t=0: k 0, 1), f(t=1: k 0, 1), g(...)
//   CB_HM  tiles 2w, 2w+1 of h_r, then of m_r
//   CB_NW  tiles 2w, 2w+1 of the norm's weight row, in every row r
//
// The other rows of the tiles hold whatever the buffers held; matrix products and the element-wise steps keep
// rows apart, and nothing of those rows is sent.
//
// Compile-time args: 0 controller tile bytes, 1 projection tile bytes, then TensorAccessorArgs of unit(h), unit(m),
//                    h, m, Wd, Wf, Wm, the norm weight (the same layouts for every gate and row of the program)
// Common runtime args: per gate Wd, Wf, Wm and the norm weight, then per row unit(h_r), unit(m_r), h_r, m_r
// Runtime args:      0 w, 1 the gate j
// Defines:           GATE_ROWS

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t CB_X = 0, CB_WD = 1, CB_WP = 6, CB_HM = 8, CB_NW = 14;
constexpr uint32_t ROWS = GATE_ROWS;
static_assert(ROWS >= 1 && ROWS <= 32, "gate_rows: 1 to 32 rows");
constexpr uint32_t WD_BYTES = get_compile_time_arg_val(0);
constexpr uint32_t WP_BYTES = get_compile_time_arg_val(1);
constexpr auto uh_args = TensorAccessorArgs<2>();
constexpr auto um_args = TensorAccessorArgs<uh_args.next_compile_time_args_offset()>();
constexpr auto h_args = TensorAccessorArgs<um_args.next_compile_time_args_offset()>();
constexpr auto m_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
constexpr auto wd_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
constexpr auto wf_args = TensorAccessorArgs<wd_args.next_compile_time_args_offset()>();
constexpr auto wm_args = TensorAccessorArgs<wf_args.next_compile_time_args_offset()>();
constexpr auto nw_args = TensorAccessorArgs<wm_args.next_compile_time_args_offset()>();
constexpr uint32_t F32_TILE = 4096, FACE1 = 1024, ROW = 64;     // a float32 face row: 16 values
constexpr uint32_t ROW_TILES = 72, STRIPES = 18, PER_GATE = ROWS > 16 ? 6 + 2 * ROWS : 4 + 4 * ROWS;
static_assert(ROWS <= 16 || GATE_FAN);
constexpr uint32_t row_index(uint32_t r) { return r + (ROWS > 16 ? (r / 16) * 16 : 0); }

// Row 0 of a float32 row tile (the first row of faces 0 and 1) to row r of the tile at dst.
#ifdef GATE_X_M
constexpr uint32_t X_TILE = GATE_X_M * 32 * 4, X_FACE = GATE_X_M * 16 * 4;
#else
constexpr uint32_t X_TILE = F32_TILE, X_FACE = FACE1;
#endif
template <typename Accessor>
inline void read_row(const Accessor& source, uint32_t tile, uint32_t dst, uint32_t r, uint32_t face = FACE1) {
    const uint64_t addr = source.get_noc_addr(tile);
    noc_async_read(addr, dst + row_index(r) * ROW, ROW);
    noc_async_read(addr + FACE1, dst + face + row_index(r) * ROW, ROW);
}
}  // namespace

void kernel_main() {
    const uint32_t w = get_arg_val<uint32_t>(0), j = get_arg_val<uint32_t>(1);
    const uint32_t base = PER_GATE * j;
    const auto wd = TensorAccessor(wd_args, get_common_arg_val<uint32_t>(base + 0), WD_BYTES);
    const auto wf = TensorAccessor(wf_args, get_common_arg_val<uint32_t>(base + 1), WP_BYTES);
    const auto wm = TensorAccessor(wm_args, get_common_arg_val<uint32_t>(base + 2), WP_BYTES);
    const auto nw = TensorAccessor(nw_args, get_common_arg_val<uint32_t>(base + 3), F32_TILE);
    const uint32_t s = w % STRIPES, n = w / STRIPES;

    // ---- the controller's operands
    cb_reserve_back(CB_X, 8);
    cb_reserve_back(CB_WD, 8);
    const uint32_t x = get_write_ptr(CB_X), wdt = get_write_ptr(CB_WD);
    // Spread the first reads over the eight banks. The destination
    // index is unchanged, preserving the controller accumulation order.
    for (uint32_t step = 0; step < 8; ++step) {
#ifdef GATE_STAGGER
        const uint32_t i = (step + w + j * 3u) & 7u;
#else
        const uint32_t i = step;
#endif
        const uint32_t k = 8 * s + i;                                 // tile of the 4608 controller inputs
        noc_async_read(wd.get_noc_addr(2 * k + n), wdt + i * WD_BYTES, WD_BYTES);
#ifdef GATE_SPLIT
        if (i >= 4) continue;
#endif
#if defined(GATE_READ_INTERLEAVE)
        // Request a row across all eight banks before starting the next.
        // Each input stripe belongs to exactly one of unit(h), unit(m).
    }
    for (uint32_t r = 0; r < ROWS; ++r) {
        const uint32_t row = base + 4 + 4 * r;
        const uint32_t addr = get_common_arg_val<uint32_t>(row + s / 9);
        for (uint32_t step = 0; step < 8; ++step) {
            const uint32_t i = (step + w + j * 3u + r) & 7u;
            const uint32_t k = 8 * (s % 9) + i;
            if (s < 9) read_row(TensorAccessor(uh_args, addr, F32_TILE), k, x + i * X_TILE, r, X_FACE);
            else read_row(TensorAccessor(um_args, addr, F32_TILE), k, x + i * X_TILE, r, X_FACE);
        }
#elif defined(GATE_READ_STATE)
        const uint32_t local = k % ROW_TILES;
        const uint32_t which = k / ROW_TILES;
        const uint32_t first = get_common_arg_val<uint32_t>(base + 4 + which);
        const uint64_t origin = which ? TensorAccessor(um_args, first, F32_TILE).get_noc_addr(local)
                                      : TensorAccessor(uh_args, first, F32_TILE).get_noc_addr(local);
        noc_async_read_one_packet_set_state(origin, ROW);
        const uint32_t delta = static_cast<uint32_t>(origin) - first;
        for (uint32_t r = 0; r < ROWS; ++r) {
            const uint32_t low = delta + get_common_arg_val<uint32_t>(base + 4 + 4 * r + which);
            const uint32_t dest = x + i * X_TILE + r * ROW;
            noc_async_read_one_packet_with_state(low, dest);
            noc_async_read_one_packet_with_state(low + FACE1, dest + X_FACE);
        }
#elif defined(GATE_READ_MATRIX)
        constexpr auto packed_args = TensorAccessorArgs<nw_args.next_compile_time_args_offset()>();
        const uint32_t group = get_common_arg_val<uint32_t>(base + 4 + k / ROW_TILES);
        const auto packed = TensorAccessor(packed_args, group, F32_TILE);
        const uint64_t origin = packed.get_noc_addr(k % ROW_TILES);
        if constexpr (X_FACE == FACE1) {
            noc_async_read(origin, x + i * X_TILE, ROWS > 16 ? F32_TILE : 2 * FACE1);
        } else {
            noc_async_read(origin, x + i * X_TILE, X_FACE);
            noc_async_read(origin + FACE1, x + i * X_TILE + X_FACE, X_FACE);
        }
#else
        for (uint32_t r = 0; r < ROWS; ++r) {
            const uint32_t row = base + 4 + 4 * r;
            if (k < ROW_TILES) {
                read_row(TensorAccessor(uh_args, get_common_arg_val<uint32_t>(row), F32_TILE), k, x + i * X_TILE, r, X_FACE);
            } else {
                read_row(TensorAccessor(um_args, get_common_arg_val<uint32_t>(row + 1), F32_TILE), k - ROW_TILES,
                         x + i * X_TILE, r, X_FACE);
            }
        }
#endif
    }
    noc_async_read_barrier();
#ifdef GATE_SPLIT
    auto* filled = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    noc_semaphore_wait(filled, 1);
    noc_semaphore_set(filled, 0);
#endif
    cb_push_back(CB_X, 8);
    cb_push_back(CB_WD, 8);

    // ---- the projection's operands
    cb_reserve_back(CB_WP, 8);
    cb_reserve_back(CB_HM, 4);
    cb_reserve_back(CB_NW, 2);
    const uint32_t wp = get_write_ptr(CB_WP), hm = get_write_ptr(CB_HM), nwt = get_write_ptr(CB_NW);
    for (uint32_t t = 0; t < 2; ++t) {
        const uint32_t column = 2 * w + t;
        for (uint32_t k = 0; k < 2; ++k) {
            noc_async_read(wf.get_noc_addr(k * ROW_TILES + column), wp + (2 * t + k) * WP_BYTES, WP_BYTES);
            noc_async_read(wm.get_noc_addr(k * ROW_TILES + column), wp + (4 + 2 * t + k) * WP_BYTES, WP_BYTES);
        }
#ifdef GATE_READ_ALL
        constexpr auto dense_args = TensorAccessorArgs<nw_args.next_compile_time_args_offset()>();
        const auto h = TensorAccessor(dense_args, get_common_arg_val<uint32_t>(base+6), F32_TILE);
        const auto m = TensorAccessor(dense_args, get_common_arg_val<uint32_t>(base+7), F32_TILE);
        noc_async_read(h.get_noc_addr(column), hm + t * F32_TILE, 2 * FACE1);
        noc_async_read(m.get_noc_addr(column), hm + (t+2) * F32_TILE, 2 * FACE1);
#elif defined(GATE_ROW_STATE)
        // Same column of same-layout DRAM rows. Reuse the bank and packet
        // size and change just the local source and destination addresses.
        constexpr uint32_t stride = ROWS > 16 ? 2 : 4;
#ifdef GATE_WRITER_M
        constexpr uint32_t sources = 1;
#else
        constexpr uint32_t sources = 2;
#endif
        for (uint32_t source = 0; source < sources; ++source) {
            const uint32_t arg = base + 6 + source;
            const uint32_t initial = get_common_arg_val<uint32_t>(arg);
            const uint64_t origin = source ? TensorAccessor(m_args, initial, F32_TILE).get_noc_addr(column)
                                           : TensorAccessor(h_args, initial, F32_TILE).get_noc_addr(column);
            const uint32_t offset = static_cast<uint32_t>(origin) - initial;
            noc_async_read_one_packet_set_state(origin, ROW);
            for (uint32_t r = 0; r < ROWS; ++r) {
                const uint32_t addr = offset + get_common_arg_val<uint32_t>(arg + stride * r);
                const uint32_t to = hm + (2 * source + t) * F32_TILE + row_index(r) * ROW;
                noc_async_read_one_packet_with_state(addr, to);
                noc_async_read_one_packet_with_state(addr + FACE1, to + FACE1);
            }
        }
#else
        for (uint32_t r = 0; r < ROWS; ++r) {
            // Wide groups receive two packed unit matrices and pairs of raw rows.
            const uint32_t row = base + 4 + (ROWS > 16 ? 2 : 4) * r;
            read_row(TensorAccessor(h_args, get_common_arg_val<uint32_t>(row + 2), F32_TILE), column,
                     hm + t * F32_TILE, r);
            read_row(TensorAccessor(m_args, get_common_arg_val<uint32_t>(row + 3), F32_TILE), column,
                     hm + (2 + t) * F32_TILE, r);
        }
#endif
#ifdef GATE_BCAST
        read_row(nw, column, nwt + t * F32_TILE, 0);
#else
        for (uint32_t r = 0; r < ROWS; ++r)
            read_row(nw, column, nwt + t * F32_TILE, r);
#endif
    }
    noc_async_read_barrier();
    cb_push_back(CB_WP, 8);
#ifdef GATE_WRITER_M
    auto* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    noc_semaphore_wait(done, 1);
    noc_semaphore_set(done, 0);
#endif
    cb_push_back(CB_HM, 4);
    cb_push_back(CB_NW, 2);
}
