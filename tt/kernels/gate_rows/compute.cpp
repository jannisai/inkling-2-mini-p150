// SPDX-License-Identifier: MIT
//
// gate_rows compute: worker w (0..35) of one message gate, rows 0 .. ROWS-1 (GATE_ROWS). See gate_rows.py for the
// roles. gate_group's compute (tt/kernels/gate_group/compute.cpp) for several rows of one gate: the matrix products
// and the element-wise steps act on every row of a tile, the two sums over workers and the norm's row sums are
// taken per row, in gate_group's order, so that every row gets the values gate_group gives that row alone.
//
//   controller  partial = x[8 tiles, rows 0..R-1] @ Wd[8 K-tiles, N-tile n]                   -> CB_PART
//   (w = 0, 18) per position p (rows 2p, 2p+1): its 18 blocks added on the SFPU in stripe order -> CB_CL page p
//   projection  f_t, g_t = c @ Wf[:, 2w+t], c @ Wm[:, 2w+t]   (t = 0, 1; c with R rows)
//               y_t = (h_t - tanh(f_t) h_t) + tanh(g_t) m_t       (whole tiles, gate_group without ROW_SFPU)
//   norm        per band b (rows 4b .. 4b+3): the sums of the squares of each row's 64 values   -> CB_NP rows 4b..
//   (w = 0)     per band: the 36 workers' sums added in worker order, rsqrt(s * (1/2304) + eps)  -> CB_INVL page b
//   output      out_t = bf16((y_t * inv_row) * w_t), rounded to nearest even as gate_group     -> CB_OUT
//
// SFPU layout (fp32 Dest): a tile holds 32 vectors, eight per face; vectors 2b and 2b+1 of a face are its rows
// 4b .. 4b+3 (even and odd columns), one row in each 8-lane sub-vector. A block of 256 bytes (four face rows)
// received in a tile is therefore two vectors, and a lane-wise sum over blocks is a sum over senders per row.
//
// Compile-time args: 0 bits of float32(1/2304), 1 bits of float32(eps)
// Runtime args:      0 w
// Defines:           GATE_ROWS

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#ifdef INKLING_BAND_SCALE
#include "../band_scale.hpp"
#endif
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#ifdef GATE_BCAST
#include "api/compute/sfpu_binary_bcast.h"
#endif
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

namespace {
constexpr uint32_t CB_X = 0, CB_WD = 1, CB_PART = 2, CB_RECV = 3, CB_CL = 4, CB_C = 5, CB_WP = 6, CB_FG = 7;
constexpr uint32_t CB_HM = 8, CB_Y = 9, CB_NP = 10, CB_RECVN = 11, CB_INVL = 12, CB_INV = 13, CB_NW = 14;
constexpr uint32_t CB_OUT = 15;
constexpr uint32_t INV_LEN_BITS = get_compile_time_arg_val(0);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(1);
constexpr uint32_t STRIPES = 18, WORKERS = 36;
constexpr int ROWS = GATE_ROWS;
constexpr uint32_t POSITIONS = (ROWS + 1) / 2;       // pairs of rows a block of the controller sums carries
constexpr int BANDS = (ROWS + 3) / 4;                 // groups of four rows of the norm
constexpr uint32_t PAIRS_HERE = GATE_FAN ? 1 : POSITIONS;
constexpr uint32_t NORMS_HERE = GATE_FAN ? 1 : BANDS;
static_assert(ROWS >= 1 && ROWS <= 32, "gate_rows: 1 to 32 rows");
static_assert(DST_ACCUM_MODE, "gate_rows: fp32_dest_acc_en must be set");
}  // namespace

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace {
using sfpi::dst_reg;
using sfpi::vFloat;
#ifdef GATE_LIVE_BLEND
#include "../gate_group/blend.hpp"
#endif

// Blocks 0 .. N-1 of the tiles in Dest (vectors 2b, 2b+1) added lane by lane, in block order, into block 0
// (gate_group's add_blocks).
template <int N>
void add_blocks() {
    vFloat even = dst_reg[0], odd = dst_reg[1];
#pragma GCC unroll 64
    for (int b = 1; b < N; ++b) {
        even = even + vFloat(dst_reg[2 * b]);
        odd = odd + vFloat(dst_reg[2 * b + 1]);
    }
    dst_reg[0] = even;
    dst_reg[1] = odd;
}

sfpi_inline vFloat rotated(vFloat v, int times) {
    for (int i = 0; i < times; ++i) {
        v = sfpi::subvec_shflror1(v);
    }
    return v;
}

// Dest 0, 1: the two y tiles. Into Dest 2, vectors 2b and 2b+1 of face 0: per band b, the sum of the squares of
// each row's 64 values in every lane of that row (gate_group's square_sum, which is band 0, for every band).
void square_bands() {
#pragma GCC unroll 4
    for (int b = 0; b < BANDS; ++b) {
        const int v = 2 * b + 8 * (b / 4);
        const int vectors[4] = {v, v+1, v+8, v+9};
        vFloat acc = 0.0f;
#pragma GCC unroll 8
        for (int i = 0; i < 8; ++i) {
            const vFloat y = dst_reg[32 * (i / 4) + vectors[i % 4]];
            acc = acc + y * y;
        }
        acc = acc + rotated(acc, 1);
        acc = acc + rotated(acc, 2);
        acc = acc + rotated(acc, 4);
        dst_reg[64 + 2 * b] = acc;
        dst_reg[65 + 2 * b] = acc;
    }
}

// Vector v of Dest 0 (y), 1 (the norm's weight), 2 (the inverse norms: each row's column-0 value, the one gate_group
// takes, in every lane of the row; write.cpp) -> Dest 0:
// (y * inv) * w rounded to bfloat16 as gate_group's finish_vector (to nearest even, the low 16 bits cleared).
sfpi_inline void finish_vector(const int v) {
#ifndef GATE_BCAST
    dst_reg[v] = vFloat(dst_reg[v]) * vFloat(dst_reg[64 + v]);
    dst_reg[v] = vFloat(dst_reg[v]) * vFloat(dst_reg[32 + v]);
#endif
    sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(vFloat(dst_reg[v]));
    sfpi::vUInt lsb = (bits >> 16) & 1;
    bits = bits + 0x7FFF;
    bits = bits + lsb;
    bits = bits & 0xFFFF0000u;
    dst_reg[v] = sfpi::as<vFloat>(bits);
}

void finish_bands() {
#pragma GCC unroll 4
    for (int b = 0; b < BANDS; ++b) {
        const int v = 2 * b + 8 * (b / 4);
        finish_vector(v);
        finish_vector(v + 1);
        finish_vector(v + 8);
        finish_vector(v + 9);
    }
}
}  // namespace
#define SFPU(function) MATH((_llk_math_eltwise_unary_sfpu_params_(function, 0, VectorMode::RC_custom)))
#else
#define SFPU(function)
#endif

namespace {
template <int N>
void add_received() {
    SFPU(add_blocks<N>);
}

inline void sfpu_init() { MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>())); }

inline void pack_out(uint32_t first, uint32_t tiles, uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    cb_reserve_back(cb, tiles);
    for (uint32_t i = 0; i < tiles; ++i) {
        pack_tile(first + i, cb);
    }
    cb_push_back(cb, tiles);
    tile_regs_release();
}

inline void copy_from(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
}  // namespace

void kernel_main() {
    const uint32_t w = get_arg_val<uint32_t>(0);
    const bool c_leader = w % STRIPES < (GATE_FAN ? POSITIONS : 1);
    const bool norm_leader = w < (GATE_FAN ? BANDS : 1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_WD, CB_PART);

    // ---- controller: one partial of c's N-tile, every row
    cb_wait_front(CB_X, 8);
    cb_wait_front(CB_WD, 8);
    reconfig_data_format<SrcOrder::Reverse>(CB_X, CB_WD);
    matmul_init(CB_X, CB_WD, 0);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 8; ++k) {
        matmul_tiles(CB_X, CB_WD, k, k, 0);
    }
    pack_out(0, 1, CB_PART);
    cb_pop_front(CB_X, 8);
    cb_pop_front(CB_WD, 8);

    if (c_leader) {
        // Per position p: the 18 stripes' blocks of rows 2p, 2p+1 in receive pages 2p, 2p+1.
        cb_wait_front(CB_RECV, 2 * PAIRS_HERE);
        for (uint32_t p = 0; p < PAIRS_HERE; ++p) {
            tile_regs_acquire();
            copy_from(CB_RECV, 2 * p, 0);
            copy_tile(CB_RECV, 2 * p + 1, 1);
            sfpu_init();
            add_received<STRIPES>();
            pack_out(0, 1, CB_CL);
        }
        cb_pop_front(CB_RECV, 2 * PAIRS_HERE);
    }

    // ---- projection: f and g of this worker's two output tiles
    cb_wait_front(CB_C, 2);
    cb_wait_front(CB_WP, 8);
    reconfig_data_format<SrcOrder::Reverse>(CB_C, CB_WP);
#ifdef GATE_DIRECT_BLEND
    // Retire both projections of one output tile before starting the
    // next. Two free FP32 Dest slots hold the residual and message.
    cb_wait_front(CB_HM, 4);
    for (uint32_t t=0; t<2; ++t) {
        reconfig_data_format<SrcOrder::Reverse>(CB_C, CB_WP);
        matmul_init(CB_C, CB_WP, 0);
        tile_regs_acquire();
        for (uint32_t k=0; k<2; ++k) {
            matmul_tiles(CB_C, CB_WP, k, 2*t+k, 0);
            matmul_tiles(CB_C, CB_WP, k, 4+2*t+k, 1);
        }
#else
    matmul_init(CB_C, CB_WP, 0);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 2; ++t) {
        for (uint32_t k = 0; k < 2; ++k) {
            matmul_tiles(CB_C, CB_WP, k, 2 * t + k, t);              // f_t
        }
    }
    for (uint32_t t = 0; t < 2; ++t) {
        for (uint32_t k = 0; k < 2; ++k) {
            matmul_tiles(CB_C, CB_WP, k, 4 + 2 * t + k, 2 + t);      // g_t
        }
    }
    pack_out(0, 4, CB_FG);
    cb_pop_front(CB_C, 2);
    cb_pop_front(CB_WP, 8);

    // ---- the blend, as message_project computes it, on whole tiles
    cb_wait_front(CB_FG, 4);
    cb_wait_front(CB_HM, 4);
    for (uint32_t t = 0; t < 2; ++t) {
        tile_regs_acquire();
        copy_from(CB_FG, t, 0);
        copy_tile(CB_FG, 2 + t, 1);
#endif
        copy_from(CB_HM, t, 2);
        copy_tile(CB_HM, 2 + t, 3);
        tanh_tile_init();
#ifdef GATE_LIVE_BLEND
        static_assert(ROWS <= 4);
        SFPU(blend_rows);
#else
        tanh_tile(0);
        tanh_tile(1);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 3, 1);
        sub_binary_tile_init();
        sub_binary_tile(2, 0, 0);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
#endif
        pack_out(0, 1, CB_Y);
    }
#ifndef GATE_DIRECT_BLEND
    cb_pop_front(CB_FG, 4);
#else
    cb_pop_front(CB_C, 2);
    cb_pop_front(CB_WP, 8);
#endif
    cb_pop_front(CB_HM, 4);

    // ---- this worker's part of every row's norm sum
    cb_wait_front(CB_Y, 2);
    tile_regs_acquire();
    copy_from(CB_Y, 0, 0);
    copy_tile(CB_Y, 1, 1);
    sfpu_init();
    SFPU(square_bands);
    pack_out(2, 1, CB_NP);

    if (norm_leader) {
        // Per band b: the 36 workers' blocks of rows 4b .. 4b+3 in receive pages 3b .. 3b+2.
        cb_wait_front(CB_RECVN, 3 * NORMS_HERE);
        for (uint32_t b = 0; b < NORMS_HERE; ++b) {
            tile_regs_acquire();
            copy_from(CB_RECVN, 3 * b, 0);
            copy_tile(CB_RECVN, 3 * b + 1, 1);
            copy_tile(CB_RECVN, 3 * b + 2, 2);
            sfpu_init();
            add_received<WORKERS>();
#ifdef INKLING_BAND_SCALE
            inkling_scale::inverse_rms<0, 2>(INV_LEN_BITS, EPS_BITS);
#else
            binop_with_scalar_tile_init();
            mul_unary_tile(0, INV_LEN_BITS);
            add_unary_tile(0, EPS_BITS);
            rsqrt_tile_init();
            rsqrt_tile(0);
#endif
            pack_out(0, 1, CB_INVL);
        }
        cb_pop_front(CB_RECVN, 3 * NORMS_HERE);
    }

    // ---- the output: (y * inv) * w per row, rounded to bfloat16 as gate_group does
    cb_wait_front(CB_INV, 1);
    cb_wait_front(CB_NW, 2);
    for (uint32_t t = 0; t < 2; ++t) {
        tile_regs_acquire();
        copy_from(CB_Y, t, 0);
        copy_from(CB_NW, t, 1);
        copy_from(CB_INV, 0, 2);
#ifdef GATE_BCAST
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        sfpu_mul_bcast_row_init();
        sfpu_mul_bcast_row(0, 1);
#endif
        sfpu_init();
        SFPU(finish_bands);
        pack_out(0, 1, CB_OUT);
    }
    cb_pop_front(CB_Y, 2);
    cb_pop_front(CB_NW, 2);
    cb_pop_front(CB_INV, 1);
}
