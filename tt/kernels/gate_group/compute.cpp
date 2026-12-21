// SPDX-License-Identifier: MIT
//
// gate_group compute: worker w (0..35) of one message gate. See gate_group.py for the formula and the roles.
//
//   controller  partial = x[8 tiles of [unit(h) | unit(m)], row 0] @ Wd[8 K-tiles, N-tile n]       -> CB_PART
//   (w = 0, 18) c[n]    = the 18 partials of N-tile n added on the SFPU in stripe order            -> CB_CL
//   projection  f_t, g_t = c @ Wf[:, 2w+t], c @ Wm[:, 2w+t]   (t = 0, 1; two K-tiles of c)
//               y_t = (h_t - tanh(f_t) h_t) + tanh(g_t) m_t      (message_project's order)       -> CB_Y
//   norm        p = sum of the squares of the 64 values of y_0, y_1 (row 0)                     -> CB_NP
//   (w = 0)     s = the 36 partials added; rsqrt(s * (1/2304) + eps) as rownorm computes it     -> CB_INVL
//   output      out_t = bf16((y_t * inv) * w_t)                                                  -> CB_OUT
//
// Only row 0 of every row tile carries values; the other rows hold whatever their operands' rows held and are
// never sent. Partials travel as 256-byte blocks (four face rows): the controller's row 0 of faces 0 and 1 in the
// block's first two rows, a norm partial in its first row, so that block b is SFPU vectors 2b and 2b+1 of the
// receive tiles and a lane-wise sum over blocks is the sum over workers.
//
// With ROW_SFPU (INKLING_GATE_ROWS=1) the blend and the output's scaling and rounding run on row 0 alone: the
// SFPU vectors 0, 1, 8 and 9 of each tile (rows 0..3 of faces 0 and 1) instead of all 32, one operation after the
// other as the whole-tile calls do it, each result stored before the next reads it. The same values in row 0.
//
// Compile-time args: 0 bits of float32(1/2304), 1 bits of float32(eps)
// Runtime args:      0 w

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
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
static_assert(DST_ACCUM_MODE, "gate_group: fp32_dest_acc_en must be set");
}  // namespace

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace {
using sfpi::dst_reg;
using sfpi::vFloat;

// Blocks 0 .. N-1 of the tiles in Dest (vectors 2b, 2b+1) added lane by lane, in block order, into block 0.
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

// Dest 0, 1: the two y tiles. Into Dest 2, vectors 0 and 1: the sum of the squares of row 0 (64 values) in every
// lane of row 0, i.e. in all 16 columns of the tile's first face row.
void square_sum() {
    constexpr int ROW_VECTORS[4] = {0, 1, 8, 9};
    vFloat acc = 0.0f;
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        const vFloat y = dst_reg[32 * (i / 4) + ROW_VECTORS[i % 4]];
        acc = acc + y * y;
    }
    acc = acc + rotated(acc, 1);
    acc = acc + rotated(acc, 2);
    acc = acc + rotated(acc, 4);
    dst_reg[64] = acc;
    dst_reg[65] = acc;
}

#ifdef ROW_SFPU
#include "blend.hpp"

// Vector v of Dest 0 (y), 1 (the norm's weight) -> Dest 0: (y * inv) * w rounded to bfloat16 as mul_unary_tile,
// mul_binary_tile and the float32 to bfloat16 typecast do it (to nearest even, the low 16 bits cleared, kept as
// float32 for the packer).
template <int v>
sfpi_inline void finish_vector(const vFloat inv) {
    dst_reg[v] = vFloat(dst_reg[v]) * inv;
    dst_reg[v] = vFloat(dst_reg[v]) * vFloat(dst_reg[32 + v]);
    sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(vFloat(dst_reg[v]));
    sfpi::vUInt lsb = (bits >> 16) & 1;
    bits = bits + 0x7FFF;
    bits = bits + lsb;
    bits = bits & 0xFFFF0000u;
    dst_reg[v] = sfpi::as<vFloat>(bits);
}

void finish_rows(uint32_t inv_bits) {
    const vFloat inv = __builtin_bit_cast(float, inv_bits);      // as ckernel::sfpu::Converter::as_float
    finish_vector<0>(inv);
    finish_vector<1>(inv);
    finish_vector<8>(inv);
    finish_vector<9>(inv);
}
#endif
}  // namespace
#define SFPU(function) MATH((_llk_math_eltwise_unary_sfpu_params_(function, 0, VectorMode::RC_custom)))
#define SFPU_WITH(function, arg) MATH((_llk_math_eltwise_unary_sfpu_params_(function, 0, VectorMode::RC_custom, arg)))
#else
#define SFPU(function)
#define SFPU_WITH(function, arg)
#endif

namespace {
template <int N>
void add_received() {
    SFPU(add_blocks<N>);
}

void sum_squares() { SFPU(square_sum); }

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
    const bool c_leader = w % STRIPES == 0, norm_leader = w == 0;
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_WD, CB_PART);

    // ---- controller: one partial of c's N-tile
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
        cb_wait_front(CB_RECV, 2);
        tile_regs_acquire();
        copy_from(CB_RECV, 0, 0);
        copy_tile(CB_RECV, 1, 1);
        sfpu_init();
        add_received<STRIPES>();
        pack_out(0, 1, CB_CL);
        cb_pop_front(CB_RECV, 2);
    }

    // ---- projection: f and g of this worker's two output tiles
    cb_wait_front(CB_C, 2);
    cb_wait_front(CB_WP, 8);
    reconfig_data_format<SrcOrder::Reverse>(CB_C, CB_WP);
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

    // ---- the blend, as message_project computes it
    cb_wait_front(CB_FG, 4);
    cb_wait_front(CB_HM, 4);
    for (uint32_t t = 0; t < 2; ++t) {
        tile_regs_acquire();
        copy_from(CB_FG, t, 0);
        copy_tile(CB_FG, 2 + t, 1);
        copy_from(CB_HM, t, 2);
        copy_tile(CB_HM, 2 + t, 3);
        tanh_tile_init();
#ifdef ROW_SFPU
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
    cb_pop_front(CB_FG, 4);
    cb_pop_front(CB_HM, 4);

    // ---- this worker's part of the norm's sum
    cb_wait_front(CB_Y, 2);
    tile_regs_acquire();
    copy_from(CB_Y, 0, 0);
    copy_tile(CB_Y, 1, 1);
    sfpu_init();
    sum_squares();
    pack_out(2, 1, CB_NP);

    if (norm_leader) {
        cb_wait_front(CB_RECVN, 3);
        tile_regs_acquire();
        copy_from(CB_RECVN, 0, 0);
        copy_tile(CB_RECVN, 1, 1);
        copy_tile(CB_RECVN, 2, 2);
        sfpu_init();
        add_received<WORKERS>();
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_LEN_BITS);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        pack_out(0, 1, CB_INVL);
        cb_pop_front(CB_RECVN, 3);
    }

    // ---- the output: (y * inv) * w, rounded to bfloat16 as the typecast does
    cb_wait_front(CB_INV, 1);
    const uint32_t inv_bits = read_tile_value(CB_INV, 0, 0);
    cb_wait_front(CB_NW, 2);
    for (uint32_t t = 0; t < 2; ++t) {
        tile_regs_acquire();
        copy_from(CB_Y, t, 0);
        copy_from(CB_NW, t, 1);
#ifdef ROW_SFPU
        sfpu_init();
        SFPU_WITH(finish_rows, inv_bits);
#else
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_bits);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
        typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(0);
#endif
        pack_out(0, 1, CB_OUT);
    }
    cb_pop_front(CB_Y, 2);
    cb_pop_front(CB_NW, 2);
    cb_pop_front(CB_INV, 1);
}
