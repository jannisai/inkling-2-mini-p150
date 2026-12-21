// SPDX-License-Identifier: MIT
//
// gate_group reader: worker w (0..35) of gate j. See gate_group.py.
//
//   CB_X   row 0 of tiles 8s .. 8s+7 of [unit(h) | unit(m)] (72 tiles each), s = w % 18
//   CB_WD  the controller's tiles (8s + i, n) of the [4608, 64] matrix, n = w / 18
//   then, while the controller runs:
//   CB_WP  Wf and Wm tiles (k, 2w + t), k, t in 0, 1, in the order f(t=0: k 0, 1), f(t=1: k 0, 1), g(...)
//   CB_HM  row 0 of tiles 2w, 2w+1 of h, then of m
//   CB_NW  row 0 of tiles 2w, 2w+1 of the norm's weight row
//
// Compile-time args: 0 controller tile bytes, 1 projection tile bytes, then TensorAccessorArgs of unit(h), unit(m),
//                    h, m, Wd, Wf, Wm, the norm weight (the same layouts for every gate of the program)
// Common runtime args: per gate, the eight addresses in that order
// Runtime args:      0 w, 1 the gate j

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t CB_X = 0, CB_WD = 1, CB_WP = 6, CB_HM = 8, CB_NW = 14;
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
constexpr uint32_t F32_TILE = 4096, FACE1 = 1024, ROW = 64;     // row 0 of a float32 face: 16 values
constexpr uint32_t ROW_TILES = 72, STRIPES = 18;

// Row 0 of a float32 row tile: the first row of faces 0 and 1.
template <typename Accessor>
inline void read_row(const Accessor& source, uint32_t tile, uint32_t dst) {
    noc_async_read(source.get_noc_addr(tile, 0), dst, ROW);
    noc_async_read(source.get_noc_addr(tile, FACE1), dst + FACE1, ROW);
}
}  // namespace

void kernel_main() {
    const uint32_t w = get_arg_val<uint32_t>(0), j = get_arg_val<uint32_t>(1);
    const uint32_t base = 8 * j;
    const auto unit_h = TensorAccessor(uh_args, get_common_arg_val<uint32_t>(base + 0), F32_TILE);
    const auto unit_m = TensorAccessor(um_args, get_common_arg_val<uint32_t>(base + 1), F32_TILE);
    const auto h = TensorAccessor(h_args, get_common_arg_val<uint32_t>(base + 2), F32_TILE);
    const auto m = TensorAccessor(m_args, get_common_arg_val<uint32_t>(base + 3), F32_TILE);
    const auto wd = TensorAccessor(wd_args, get_common_arg_val<uint32_t>(base + 4), WD_BYTES);
    const auto wf = TensorAccessor(wf_args, get_common_arg_val<uint32_t>(base + 5), WP_BYTES);
    const auto wm = TensorAccessor(wm_args, get_common_arg_val<uint32_t>(base + 6), WP_BYTES);
    const auto nw = TensorAccessor(nw_args, get_common_arg_val<uint32_t>(base + 7), F32_TILE);
    const uint32_t s = w % STRIPES, n = w / STRIPES;

    // ---- the controller's operands
    cb_reserve_back(CB_X, 8);
    cb_reserve_back(CB_WD, 8);
    const uint32_t x = get_write_ptr(CB_X), wdt = get_write_ptr(CB_WD);
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t k = 8 * s + i;                                 // tile of the 4608 controller inputs
        if (k < ROW_TILES) {
            read_row(unit_h, k, x + i * F32_TILE);
        } else {
            read_row(unit_m, k - ROW_TILES, x + i * F32_TILE);
        }
        noc_async_read(wd.get_noc_addr(2 * k + n), wdt + i * WD_BYTES, WD_BYTES);
    }
    noc_async_read_barrier();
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
        read_row(h, column, hm + t * F32_TILE);
        read_row(m, column, hm + (2 + t) * F32_TILE);
        read_row(nw, column, nwt + t * F32_TILE);
    }
    noc_async_read_barrier();
    cb_push_back(CB_WP, 8);
    cb_push_back(CB_HM, 4);
    cb_push_back(CB_NW, 2);
}
