// SPDX-License-Identifier: Apache-2.0
//
// rowproj reader: one bf16 row x [1,1,1,K] times a bf16 matrix W [1,1,K,N], as a decode projection that uses the
// whole grid: the output's N tiles are shared out over n_tiles groups of S "stripes", one core each. Core (n, s)
// reads the s-th K-slice of x (only the valid row of every tile) and of W's n-th N-tile, and its compute kernel
// forms the partial dot products of that slice; the group's leader (s = 0) adds the partials of the other stripes.
//
// Design references and upstream attribution are recorded in ../SOURCE_NOTES.md.
//
// Compile-time args: 0 cb_x, 1 cb_w, 2 kt (K tiles per stripe), 3 n_tiles, 4 S (stripes per tile), 5 grid_x,
//                    then TensorAccessorArgs: x, W
// Common runtime args: 0 x address, 1 W address
// Define ROWPROJ_TILES=T (wide outputs, more N tiles than cores; S must be 1): core c computes the T output tiles
//                    c*T .. c*T+T-1 from the whole K. The weights of one output tile are read, pushed and consumed
//                    as a unit, so the compute kernel works on tile t while this kernel reads tile t+1. Without the
//                    define the kernel is the one-tile-per-core program, unchanged.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_W = get_compile_time_arg_val(1);
constexpr uint32_t KT = get_compile_time_arg_val(2);
constexpr uint32_t N_TILES = get_compile_time_arg_val(3);
constexpr uint32_t S = get_compile_time_arg_val(4);
constexpr uint32_t GRID_X = get_compile_time_arg_val(5);
#ifdef ROWPROJ_FP32
constexpr uint32_t VALUE_BYTES = 4;
#else
constexpr uint32_t VALUE_BYTES = 2;
#endif
constexpr uint32_t INPUT_TILE = 32 * 32 * VALUE_BYTES;
constexpr uint32_t FACE = 16 * 16 * VALUE_BYTES;      // one face of a bf16 tile
// Define ROWPROJ_X_BF16 (with ROWPROJ_FP32): x is bf16 and W float32; x tiles are half the size.
#ifdef ROWPROJ_X_BF16
static_assert(VALUE_BYTES == 4, "rowproj: a bf16 row against float32 weights only");
constexpr uint32_t X_TILE = 32 * 32 * 2;
constexpr uint32_t X_FACE = 16 * 16 * 2;
#else
constexpr uint32_t X_TILE = INPUT_TILE;
constexpr uint32_t X_FACE = FACE;
#endif
constexpr auto x_args = TensorAccessorArgs<6>();
constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
static_assert(KT >= 1, "rowproj: empty K slice");
#ifdef ROWPROJ_TILES
constexpr uint32_t T = ROWPROJ_TILES;
static_assert(T >= 2 && S == 1, "rowproj: several output tiles per core need one stripe per tile");
#endif
}  // namespace

void kernel_main() {
    const uint32_t task = get_absolute_logical_y() * GRID_X + get_absolute_logical_x();
    const uint32_t n = task / S;
    const uint32_t s = task % S;
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), X_TILE);
    const auto w = TensorAccessor(w_args, get_common_arg_val<uint32_t>(1), INPUT_TILE);

#ifdef ROWPROJ_TILES
    // x once, then the weights of each output tile of this core as one unit.
    cb_reserve_back(CB_X, KT);
    const uint32_t xrow = get_write_ptr(CB_X);
    for (uint32_t i = 0; i < KT; ++i) {
        noc_async_read(x.get_noc_addr(i, 0), xrow + i * X_TILE, 64);
        noc_async_read(x.get_noc_addr(i, X_FACE), xrow + i * X_TILE + X_FACE, 64);
    }
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t nt = n * T + t;                                      // output tile (s == 0, n == task)
        if (nt >= N_TILES) {
            break;                                                          // the last core may have fewer tiles
        }
        cb_reserve_back(CB_W, KT);
        const uint32_t wtile = get_write_ptr(CB_W);
        for (uint32_t i = 0; i < KT; ++i) {
            noc_async_read_tile(i * N_TILES + nt, w, wtile + i * INPUT_TILE);
        }
        noc_async_read_barrier();
        if (t == 0) {
            cb_push_back(CB_X, KT);
        }
        cb_push_back(CB_W, KT);
    }
    (void)s;
    return;
#endif
#ifndef ROWPROJ_SPLIT_READ
    cb_reserve_back(CB_X, KT);
    const uint32_t xdst = get_write_ptr(CB_X);
#endif
    cb_reserve_back(CB_W, KT);
    const uint32_t wdst = get_write_ptr(CB_W);
#ifdef ROWPROJ_STRIPE_BURST
    constexpr uint32_t banks = 8, burst = ROWPROJ_STRIPE_BURST;
    static_assert(KT % burst == 0 && N_TILES == 32 && S == 3);
#ifndef ROWPROJ_SPLIT_READ
#error "The other data mover must supply the activation tile stripe"
#endif
    // Packed page order is [column group, K tile, bank]. Successive K tiles
    // for this column occupy contiguous addresses on its DRAM bank.
    const uint32_t first = (n / banks * (KT * S) + s * KT) * banks + n % banks;
    for (uint32_t i = 0; i < KT; i += burst) {
        noc_async_read(w.get_noc_addr(first + i * banks), wdst + i * INPUT_TILE, burst * INPUT_TILE);
    }
#else
    for (uint32_t i = 0; i < KT; ++i) {
        const uint32_t page = s * KT + i;                               // x tile and W row-tile of this K step
#ifndef ROWPROJ_SPLIT_READ
        // Row 0 of the x tile: face 0 at byte 0, face 1 at byte 512. 64 bytes per face (rows 0-1; row 1 is unused).
#ifdef ROWPROJ_TWO_ROWS
        constexpr uint32_t half = KT * S / 2;
        const auto src = TensorAccessor(x_args,get_common_arg_val<uint32_t>(page < half ? 0 : 2),X_TILE);
        const uint32_t row_page = page % half;
#else
        const auto& src = x;
        const uint32_t row_page = page;
#endif
        noc_async_read(src.get_noc_addr(row_page,0),xdst+i*X_TILE,64);
        noc_async_read(src.get_noc_addr(row_page,X_FACE),xdst+i*X_TILE+X_FACE,64);
#endif
        noc_async_read_tile(page * N_TILES + n, w, wdst + i * INPUT_TILE);
    }
#endif
    noc_async_read_barrier();
#ifndef ROWPROJ_SPLIT_READ
    cb_push_back(CB_X, KT);
#endif
    cb_push_back(CB_W, KT);
}
