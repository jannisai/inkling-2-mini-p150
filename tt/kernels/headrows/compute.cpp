// SPDX-License-Identifier: MIT
//
// headrows compute: per-head clip or norm of a projection output, with the short-conv tap sum in front of it,
// as one device program.
//
//   y      = x [* w] [+ sum_j state_j * w_state_j]         all [H, hd], head h on tile row h
//   s_h    = min(thr / (sqrt(sum_k y_hk^2) + clip_eps), 1)   (clip)
//          = rsqrt(sum_k y_hk^2 / hd + eps)                  (rms)
//   out_hk = y_hk * s_h                                      packed as float32 or bfloat16
//
// This is the decode form of: ShortConvolution (static taps, scale folded) -> reshape -> l2_clip / rms_norm
// -> cast, and of the Q and rel-bias clips (no state). Float32 in Dest and SFPU arithmetic throughout, as in
// rownorm; the only rounding to bfloat16 is the final pack.
//
// Three stages:
//   0  y, tile by tile, packed to cb_y                       (skipped when there is neither w nor state)
//   A  all tiles of y in one Dest section: square, row reduce across the tiles. tt-metal's SFPU row reduce leaves
//      row h's sum in column 0 of tile 0. The scalar formula runs on that tile; it is packed to cb_stat.
//   B  the per-head scales must multiply every column of their row. The unpack thread spreads column 0 across
//      each valid row of the cb_stat tile in L1 (plain 32-bit copies, so the values are untouched), and the tile
//      is then an ordinary second operand: out = y * stat for each tile.
//
// Written against tt-metal main 4e703b1, from tt-metal's own headers only. Beyond what rownorm already uses
// on the card: add_binary_tile, sqrt_tile, rdiv_tile, unary_min_tile, get_tile_address,
// pack_reconfig_data_format.
//
// Dense tiles (HEADROWS_DENSE, 8 heads of 128; reader.cpp): every [8, 128] matrix is one tile, row 8t + h = columns
// 32t .. 32t+31 of head h, so stage 0 and the products touch one tile instead of four mostly empty ones. Stages A
// and B become two SFPU passes over that tile. An SFPU vector is rows 4g .. 4g+3 of a face (even or odd columns);
// with this layout its row i belongs to head 4*(g % 2) + i in every face, so the squares of all vectors with g even
// (heads 0..3) and with g odd (heads 4..7) are added lane by lane, then across the 8 lanes of each row: two vectors
// with the eight sums, each in every lane of its row. The scalar formula runs on the tile that holds them (the
// stock tile functions; only those two vectors are used), and the second pass multiplies every vector of y by the
// one of the two that matches its rows. The sums add the same squares in another order than the row reduce.
//
// Compile-time args: 0 cb_x, 1 cb_w, 2 cb_state, 3 cb_wstate, 4 cb_y, 5 cb_stat, 6 cb_out,
//                    7 H, 8 hd, 9 n_state, 10 mode (0 clip, 1 rms),
//                    11 bits of float32: clip threshold | 1/hd,   12 bits of float32: clip eps | rms eps,
//                    13 cb_tau (HEADROWS_TAU)
// Defines:           HEADROWS_HAS_W, HEADROWS_HAS_STATE, HEADROWS_DEBUG_STAT (output = the broadcast scales),
//                    HEADROWS_TAU (s_h is multiplied by the position's tau, which the reader puts into column 0
//                    of every row of the one tile in cb_tau: out_hk = y_hk * (s_h * tau))

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rdiv.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#ifdef INKLING_BAND_SCALE
#include "../band_scale.hpp"
#endif
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#ifdef HEADROWS_BF16_CAST
#include "api/compute/eltwise_unary/typecast.h"
#endif
#ifdef HEADROWS_KEEP
#include "api/compute/sfpu_binary_bcast.h"
#endif

#ifdef HEADROWS_DENSE
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace {
using sfpi::dst_reg;
using sfpi::vFloat;

// every lane of each 8-lane row of v: the sum of that row's lanes
sfpi_inline vFloat row_total(vFloat v) {
    v = v + sfpi::subvec_shflror1(v);
    v = v + sfpi::subvec_shflror1(sfpi::subvec_shflror1(v));
    vFloat r = v;
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        r = sfpi::subvec_shflror1(r);
    }
    return v + r;
}

// SFPU vector v of a tile: face v / 8, rows 4g .. 4g+3 with g = (v % 8) / 2, even or odd columns. Heads 0..3 sit in
// the vectors with g even, heads 4..7 in those with g odd.
constexpr bool low_heads(int v) { return ((v % 8) / 2) % 2 == 0; }

// Dest 0: y (dense). Into Dest 1, vectors 0 and 1: the sum of the squares of heads 0..3 and 4..7, row i of the vector
// for head i (+4), in all of its lanes.
void dense_head_sums() {
    vFloat low = 0.0f, high = 0.0f;
#pragma GCC unroll 32
    for (int v = 0; v < 32; ++v) {
        const vFloat y = dst_reg[v];
        if (low_heads(v)) {
            low = low + y * y;
        } else {
            high = high + y * y;
        }
    }
    dst_reg[32] = row_total(low);
    dst_reg[33] = row_total(high);
}

// Dest 0: y (dense), Dest 1 vectors 0 and 1: the per-head scales -> Dest 0: y * scale of its head
void dense_apply_scale() {
    const vFloat low = dst_reg[32], high = dst_reg[33];
#pragma GCC unroll 32
    for (int v = 0; v < 32; ++v) {
        dst_reg[v] = vFloat(dst_reg[v]) * (low_heads(v) ? low : high);
    }
}
}  // namespace
#define HEADROWS_SFPU(function) MATH((_llk_math_eltwise_unary_sfpu_params_(function, 0, VectorMode::RC_custom)))
#else
#define HEADROWS_SFPU(function)
#endif
#endif

namespace {
inline void pack_one(uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb, 1);
    pack_tile(0, cb);
    tile_regs_release();
    cb_push_back(cb, 1);
}

// For each of the first n_rows tile rows of a float32 tile in L1, copies the word in column 0 to the other 31
// columns. A float32 tile is faces 0..3 of 256 words; tile row r is row r%16 of faces 2*(r/16) and 2*(r/16)+1.
inline void spread_column0(uint32_t tile_addr, uint32_t n_rows) {
    volatile uint32_t* const tile = reinterpret_cast<volatile uint32_t*>(tile_addr);
    for (uint32_t r = 0; r < n_rows; ++r) {
        volatile uint32_t* const left = tile + (2 * (r >> 4)) * 256 + (r & 15) * 16;
        const uint32_t v = left[0];
        for (uint32_t k = 1; k < 16; ++k) {
            left[k] = v;
        }
        for (uint32_t k = 0; k < 16; ++k) {
            left[256 + k] = v;
        }
    }
}
}  // namespace

static inline void normalize_one_token() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_state = get_compile_time_arg_val(2);
    constexpr uint32_t cb_wstate = get_compile_time_arg_val(3);
    constexpr uint32_t cb_y = get_compile_time_arg_val(4);
    constexpr uint32_t cb_stat = get_compile_time_arg_val(5);
    constexpr uint32_t cb_out = get_compile_time_arg_val(6);
    constexpr uint32_t n_rows = get_compile_time_arg_val(7);
    constexpr uint32_t head_dim = get_compile_time_arg_val(8);
    constexpr uint32_t n_state = get_compile_time_arg_val(9);
    constexpr uint32_t mode = get_compile_time_arg_val(10);
    constexpr uint32_t p0_bits = get_compile_time_arg_val(11);
    constexpr uint32_t p1_bits = get_compile_time_arg_val(12);
#ifdef HEADROWS_DENSE
    constexpr uint32_t n_tiles = 1;  // the [8, 128] matrices as dense tiles
    static_assert(n_rows == 8 && head_dim == 128, "headrows: dense tiles hold 8 heads of 128");
#else
    constexpr uint32_t n_tiles = (head_dim + 31) / 32;
#endif
    constexpr uint32_t ONE_BITS = 0x3f800000;

    static_assert(n_tiles >= 1 && n_tiles <= 4, "headrows: hd must be at most 128");
    static_assert(n_rows >= 1 && n_rows <= 32, "headrows: at most 32 heads");
    static_assert(DST_ACCUM_MODE, "headrows: fp32_dest_acc_en must be set");

#if defined(HEADROWS_HAS_W) || defined(HEADROWS_HAS_STATE)
    constexpr uint32_t cb_src = cb_y;  // stages A and B read y from here
#else
    constexpr uint32_t cb_src = cb_x;
#endif

#ifndef HEADROWS_KEEP
    // All compute-side buffers before the output are float32, so one packer setup serves cb_y and cb_stat.
    compute_kernel_hw_startup(cb_x, cb_stat);
    copy_init(cb_x);
#endif

#ifdef HEADROWS_KEEP
    // A 32-token head needs at most four FP32 tiles. Full Dest mode
    // leaves four more for the original vectors during the reduction.
    static_assert(n_rows == 32 && n_state == 0 && n_tiles <= 4);
#ifdef HEADROWS_STENCIL
    // Four adjacent feature tiles share a head. Keep each stencil result
    // in Dest 4..7, then pass the same unrounded inputs to the norm.
    static_assert(n_tiles == 4);
    cb_wait_front(cb_x, 16);
    cb_wait_front(cb_w, 16);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4; ++t) {
        for (uint32_t lag = 0; lag < 4; ++lag) {
            copy_tile(cb_x, 4 * t + lag, 1);
            copy_tile(cb_w, 4 * t + lag, 2);
            mul_binary_tile_init();
            if (lag == 0) {
                mul_binary_tile(1, 2, 4 + t);
            } else {
                mul_binary_tile(1, 2, 1);
                add_binary_tile_init();
                add_binary_tile(4 + t, 1, 4 + t);
            }
        }
        copy_tile(cb_x, 4 * t, 1);
        add_binary_tile_init();
        add_binary_tile(4 + t, 1, 4 + t);
        binop_with_scalar_tile_init();
        mul_unary_tile(4 + t, HEADROWS_STENCIL);
    }
#ifndef HEADROWS_PIN
    cb_pop_front(cb_w, 16);
#endif
    cb_pop_front(cb_x, 16);
    mul_binary_tile_init();
    for (uint32_t t = 0; t < n_tiles; ++t) {
        mul_binary_tile(t + 4, t + 4, t);
    }
#else
    cb_wait_front(cb_x, n_tiles);
#ifdef HEADROWS_HAS_W
    cb_wait_front(cb_w, n_tiles);
#endif
    tile_regs_acquire();
#ifdef HEADROWS_NARROW
    // Load the BF16 source first. Keep its expanded FP32 tiles live
    // across the switch to FP32 channel gains, once per head.
    reconfig_data_format_srca(cb_x);
    copy_init(cb_x);
    for (uint32_t t = 0; t < n_tiles; ++t) copy_tile(cb_x, t, t + 4);
    reconfig_data_format_srca(cb_w);
    copy_init(cb_w);
#endif
    mul_binary_tile_init();
    for (uint32_t t = 0; t < n_tiles; ++t) {
#ifndef HEADROWS_NARROW
        copy_tile(cb_x, t, t + 4);
#endif
#ifdef HEADROWS_HAS_W
        copy_tile(cb_w, t, t);
        mul_binary_tile(t + 4, t, t + 4);
#endif
        mul_binary_tile(t + 4, t + 4, t);
    }
#endif  // HEADROWS_STENCIL
#else
    // ---- Stage 0: y = [sum_j state_j * w_state_j +] x [* w] ---------------------------------------------
#if defined(HEADROWS_HAS_W) || defined(HEADROWS_HAS_STATE)
    cb_wait_front(cb_x, n_tiles);
#ifdef HEADROWS_HAS_W
    cb_wait_front(cb_w, n_tiles);
#endif
#ifdef HEADROWS_HAS_STATE
    cb_wait_front(cb_state, n_state * n_tiles);
    cb_wait_front(cb_wstate, n_state * n_tiles);
#endif
    for (uint32_t t = 0; t < n_tiles; ++t) {
        tile_regs_acquire();
#ifdef HEADROWS_HAS_STATE
        // Dest 0 accumulates, 1 and 2 hold operands. Same order as the reference: taps first, x last.
        copy_tile(cb_state, t, 0);
        copy_tile(cb_wstate, t, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        for (uint32_t j = 1; j < n_state; ++j) {
            copy_tile(cb_state, j * n_tiles + t, 1);
            copy_tile(cb_wstate, j * n_tiles + t, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        copy_tile(cb_x, t, 1);
#ifdef HEADROWS_HAS_W
        copy_tile(cb_w, t, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
#endif
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
#else
        copy_tile(cb_x, t, 0);
        copy_tile(cb_w, t, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
#endif
        pack_one(cb_y);
    }
    cb_pop_front(cb_x, n_tiles);
#ifdef HEADROWS_HAS_W
    cb_pop_front(cb_w, n_tiles);
#endif
#ifdef HEADROWS_HAS_STATE
    cb_pop_front(cb_state, n_state * n_tiles);
    cb_pop_front(cb_wstate, n_state * n_tiles);
#endif
#endif

#endif  // Stage 0
#ifdef HEADROWS_DENSE
    // ---- Stages A and B on the dense tile: the per-head scales in Dest 1, vectors 0 and 1 ------------------
    cb_wait_front(cb_src, 1);
    tile_regs_acquire();
    copy_init(cb_src);
    copy_tile(cb_src, 0, 0);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    HEADROWS_SFPU(dense_head_sums);
    if constexpr (mode == 0) {
#ifdef INKLING_BAND_SCALE
        // Eight sums occupy the first two vectors of Dest 1.
        sqrt_tile_init();
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sqrt,
             (APPROX, 2, DST_ACCUM_MODE, false), 1, VectorMode::RC_custom));
        binop_with_scalar_tile_init();
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar,
             (APPROX, ADD_UNARY, 2, DST_ACCUM_MODE), 1, VectorMode::RC_custom, p1_bits));
        rdiv_tile_init();
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rdiv,
             (APPROX, DST_ACCUM_MODE, RoundingMode::None, 2), 1, VectorMode::RC_custom, p0_bits));
        unary_min_tile_init();
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_max_min,
             (false, APPROX, 2), 1, VectorMode::RC_custom, ONE_BITS));
#else
        sqrt_tile_init();
        sqrt_tile(1);
        binop_with_scalar_tile_init();
        add_unary_tile(1, p1_bits);
        rdiv_tile_init();
        rdiv_tile(1, p0_bits);
        unary_min_tile_init();
        unary_min_tile(1, ONE_BITS);
#endif
    } else {
#ifdef INKLING_BAND_SCALE
        inkling_scale::inverse_rms<1, 2>(p0_bits, p1_bits);
#else
        binop_with_scalar_tile_init();
        mul_unary_tile(1, p0_bits);
        add_unary_tile(1, p1_bits);
        rsqrt_tile_init();
        rsqrt_tile(1);
#endif
    }
#ifdef HEADROWS_TAU
    constexpr uint32_t cb_tau = get_compile_time_arg_val(13);
    cb_wait_front(cb_tau, 1);
    copy_init(cb_tau);
    copy_tile(cb_tau, 0, 2);  // tau in every lane of face 0's rows 0..3 (reader.cpp)
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
#endif
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    HEADROWS_SFPU(dense_apply_scale);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_out);
    cb_reserve_back(cb_out, 1);
    pack_tile(0, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
    cb_pop_front(cb_src, 1);
#ifdef HEADROWS_TAU
    cb_pop_front(cb_tau, 1);
#endif
#else
#ifndef HEADROWS_KEEP
    // ---- Stage A: per-head scale in column 0 of one tile -------------------------------------------------
    cb_wait_front(cb_src, n_tiles);
    tile_regs_acquire();
    for (uint32_t t = 0; t < n_tiles; ++t) {
        copy_tile(cb_src, t, t);
    }
    mul_binary_tile_init();
    for (uint32_t t = 0; t < n_tiles; ++t) {
        mul_binary_tile(t, t, t);
    }
#endif  // HEADROWS_KEEP
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0, n_tiles, 1);
    // Tile 0, column 0, row h now holds sum_k y_hk^2. The other columns hold partial sums and are overwritten
    // by the spread below before anything reads them.
    if constexpr (mode == 0) {
        sqrt_tile_init();
        sqrt_tile(0);
        binop_with_scalar_tile_init();
        add_unary_tile(0, p1_bits);
        rdiv_tile_init();
        rdiv_tile(0, p0_bits);
        unary_min_tile_init();
        unary_min_tile(0, ONE_BITS);
    } else {
        binop_with_scalar_tile_init();
        mul_unary_tile(0, p0_bits);
        add_unary_tile(0, p1_bits);
        rsqrt_tile_init();
        rsqrt_tile(0);
    }
#ifdef HEADROWS_TAU
    constexpr uint32_t cb_tau = get_compile_time_arg_val(13);
    cb_wait_front(cb_tau, 1);
    copy_init(cb_tau);
    copy_tile(cb_tau, 0, 1);  // tile 1 held the squares of y's second tile; tile 0 is all that is left of them
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
#endif
#ifdef HEADROWS_KEEP
    sfpu_mul_bcast_col_init();
    for (uint32_t t = 0; t < n_tiles; ++t)
        sfpu_mul_bcast_col(t + 4, 0);
#ifdef HEADROWS_GAIN
    binop_with_scalar_tile_init();
    for (uint32_t t = 0; t < n_tiles; ++t)
        mul_unary_tile(t + 4, HEADROWS_GAIN);
#endif
#ifdef HEADROWS_BF16_CAST
    // Cache writes use TTNN typecast's round-to-nearest-even, including
    // exact half-way cases where the bare packer can round upwards.
    typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
    for (uint32_t t = 0; t < n_tiles; ++t)
        typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(t + 4);
#endif
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_out, n_tiles);
    for (uint32_t t = 0; t < n_tiles; ++t)
        pack_tile(t + 4, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, n_tiles);
#ifndef HEADROWS_STENCIL
    cb_pop_front(cb_x, n_tiles);
#endif
#ifdef HEADROWS_HAS_W
    cb_pop_front(cb_w, n_tiles);
#endif
#else
    pack_one(cb_stat);

    // ---- spread each head's scale across its row, in L1 --------------------------------------------------
    cb_wait_front(cb_stat, 1);
    const uint32_t stat_addr = get_tile_address(cb_stat, 0);
    UNPACK((spread_column0(stat_addr, n_rows)));
    (void)stat_addr;

    // ---- Stage B: out = y * scale ------------------------------------------------------------------------
    pack_reconfig_data_format(cb_out);
#ifdef HEADROWS_TAU
    copy_init(cb_src);  // the last copy set up was cb_tau's (same format; set up again for the record)
#endif
    for (uint32_t t = 0; t < n_tiles; ++t) {
        tile_regs_acquire();
#ifdef HEADROWS_DEBUG_STAT
        copy_tile(cb_stat, 0, 0);
#else
        copy_tile(cb_src, t, 0);
        copy_tile(cb_stat, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
#endif
#ifdef HEADROWS_GAIN
        binop_with_scalar_tile_init();
        mul_unary_tile(0,HEADROWS_GAIN);
#endif
#ifdef HEADROWS_BF16_CAST
        typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
        typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(0);
#endif
        pack_one(cb_out);
    }
    cb_pop_front(cb_stat, 1);
    cb_pop_front(cb_src, n_tiles);
#ifdef HEADROWS_TAU
    cb_pop_front(cb_tau, 1);
#endif
#endif  // HEADROWS_KEEP
#endif  // HEADROWS_DENSE
}

void kernel_main() {
#ifdef HEADROWS_PREFILL
#ifdef HEADROWS_KEEP
    // The only pack is the final output. Configure once for the full
    // worker interval, without restarting the pipeline on every tile.
    constexpr uint32_t src = get_compile_time_arg_val(0);
    constexpr uint32_t out = get_compile_time_arg_val(6);
    compute_kernel_hw_startup(src, out);
    copy_init(src);
#endif
    const uint32_t tokens = get_arg_val<uint32_t>(0);
    for (uint32_t t = 0; t < tokens; ++t) normalize_one_token();
#ifdef HEADROWS_PIN
    cb_pop_front(get_compile_time_arg_val(1), 16);
#endif
#else
    normalize_one_token();
#endif
}
