// SPDX-License-Identifier: MIT
//
// attn_row compute: worker (g, s) of the sliding attention of one decode row. See attn_row.py for what is computed
// and read.cpp for the operands.
//
// Per chunk of at most 7 key tiles (Dest holds 7 score tiles and the statistics tile):
//   window   Dest[j] = T[a+j] @ SH0 + T[a+j+1] @ SH1        the reversed table's columns E-1-pos+32j+c, exactly
//            packed as float32 tiles
//   scores   Dest[j] = Q @ K[j]^T (bf16) + R @ WIN[j] (float32) [+ ONES @ MASK on the end tiles of the window]
//            rows 0..2: z of the three heads of g over the 32 keys of tile j
//   softmax  on the SFPU, rows 0..3 only (vectors 0, 1, 8, 9 of a tile): m = max z, p = exp(scale (z - m)),
//            l = sum p; p in place, m and l into the statistics tile (vector 0: m, vector 1: l)
//   values   Dest[0..3] = P @ V                              the unnormalized output rows, float32
// Every chunk is one partial (four output tiles and the statistics tile), which write.cpp hands to worker (g, 0); a
// worker without key tiles sends one empty partial. Worker (g, 0) then combines the partials of its head (at most
// 6) with the sink, normalizes, applies the gate and rounds to bfloat16:
//   m_f = max(m_p, sink), w_p = exp(scale (m_p - m_f)), l_f = sum w_p l_p + exp(scale (sink - m_f))
//   out = round_bf16( (sum w_p O_p) / l_f * sigmoid(gate_pre) )
//
// Dest is the full-sync float32 Dest: 8 tiles. Tile 7 holds the statistics, later the weights of the partials.
// Rows 3..31 of every tile carry whatever their operands' rows hold; no row is mixed with another.
//
// Compile-time args: 0 splits S (unused here), 1 float32 bits of the attention scale, 2 MAX_TILES (7)
// Runtime args:      0 s (0: this worker also combines)

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

namespace {
constexpr uint32_t CB_Q = 0, CB_R = 1, CB_K = 2, CB_V = 3, CB_T = 4, CB_SH = 5, CB_WIN = 6, CB_MASK = 7, CB_E0 = 8;
constexpr uint32_t CB_P = 9, CB_O = 10, CB_ML = 11, CB_RECV = 12, CB_SINK = 13, CB_GATE = 14, CB_OUT = 15;
constexpr uint32_t CB_INFO = 16;
constexpr uint32_t MAX_TILES = get_compile_time_arg_val(2);
constexpr uint32_t STATS = 7, SINK = 6, HD_TILES = 4;
static_assert(MAX_TILES == 7, "attn_row: Dest holds 7 score tiles beside the statistics tile");
static_assert(DST_ACCUM_MODE, "attn_row: fp32_dest_acc_en must be set");
}  // namespace

#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace {
using sfpi::dst_reg;
using sfpi::vFloat;

constexpr float SCALE = __builtin_bit_cast(float, get_compile_time_arg_val(1));
// The SFPU vectors of rows 0..3 of a tile in a float32 Dest: face 0 even and odd columns, face 1 even and odd
// columns. In each, lanes 8r .. 8r+7 belong to row r.
constexpr int ROW_VECTORS[4] = {0, 1, 8, 9};

sfpi_inline vFloat rotated(vFloat v, int times) {
    for (int i = 0; i < times; ++i) {
        v = sfpi::subvec_shflror1(v);
    }
    return v;
}

// Every lane: the maximum (the sum) of the 8 lanes of its row.
sfpi_inline vFloat row_max(vFloat v) {
    v = sfpi::max(v, rotated(v, 1));
    v = sfpi::max(v, rotated(v, 2));
    return sfpi::max(v, rotated(v, 4));
}

sfpi_inline vFloat row_sum(vFloat v) {
    v = v + rotated(v, 1);
    v = v + rotated(v, 2);
    return v + rotated(v, 4);
}

sfpi_inline vFloat exp_of(vFloat x) { return ckernel::sfpu::_sfpu_exp_fp32_accurate_(x); }

// bfloat16 keeps the upper 16 bits; round to nearest, ties to even, as the typecast kernel does.
sfpi_inline vFloat round_bf16(vFloat x) {
    sfpi::vInt bits = sfpi::as<sfpi::vInt>(x);
    sfpi::vInt odd = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 16) & 1;
    bits = bits + 0x7fff;
    bits = bits + odd;
    bits = bits & 0xffff0000;
    return sfpi::as<vFloat>(bits);
}

// Scores of C key tiles in Dest 0..C-1 -> probabilities in place, m and l in the statistics tile. m and l live in
// Dest between the exponentials, which need most of the SFPU's registers.
template <int C, int V>
void score_rows() {
    vFloat m = dst_reg[V + ROW_VECTORS[0]];
#pragma GCC unroll 28
    for (int i = 0; i < 4 * C; ++i) {
        m = sfpi::max(m, vFloat(dst_reg[32 * (i / 4) + V + ROW_VECTORS[i % 4]]));
    }
    dst_reg[32 * STATS + V + 0] = row_max(m);
    dst_reg[32 * STATS + V + 1] = 0.0f;
#pragma GCC unroll 28
    for (int i = 0; i < 4 * C; ++i) {
        const int v = 32 * (i / 4) + V + ROW_VECTORS[i % 4];
        vFloat p = exp_of((vFloat(dst_reg[v]) - vFloat(dst_reg[32 * STATS + V + 0])) * SCALE);
        dst_reg[v] = p;
        dst_reg[32 * STATS + V + 1] = vFloat(dst_reg[32 * STATS + V + 1]) + p;
    }
    dst_reg[32 * STATS + V + 1] = row_sum(dst_reg[32 * STATS + V + 1]);
}

template <int C>
void softmax() {
    score_rows<C, 0>();
#ifdef ATTN_TWO_ROWS
    score_rows<C, 2>();
#endif
}

// Rows 0..3 of Dest 0..3 to zero, before the values accumulate there.
void clear_output() {
#pragma GCC unroll 16
    for (int i = 0; i < 16; ++i) {
        dst_reg[32 * (i / 4) + ROW_VECTORS[i % 4]] = 0.0f;
#ifdef ATTN_TWO_ROWS
        dst_reg[32 * (i / 4) + 2 + ROW_VECTORS[i % 4]] = 0.0f;
#endif
    }
}

// A worker without keys: an empty partial (its weight becomes zero).
void empty_partial() {
    clear_output();
#ifdef ATTN_TWO_ROWS
    dst_reg[32 * STATS + 2] = -1.0e30f;
    dst_reg[32 * STATS + 3] = 0.0f;
#endif
    dst_reg[32 * STATS + 0] = -1.0e30f;
    dst_reg[32 * STATS + 1] = 0.0f;
}

// Dest 0..P-1: the statistics tiles of the partials, Dest 6: the sink. Into Dest 7: vector p the weight of partial
// p, vector P the inverse of the total; vector 31 keeps m_f meanwhile.
template <int P, int V, int D>
void row_weights() {
    vFloat m = dst_reg[32 * SINK + V];
#pragma GCC unroll 6
    for (int p = 0; p < P; ++p) {
        m = sfpi::max(m, vFloat(dst_reg[32 * p + V]));
    }
    dst_reg[32 * STATS + 31] = m;
    dst_reg[32 * STATS + 30] = exp_of((vFloat(dst_reg[32 * SINK + V]) - m) * SCALE);
#pragma GCC unroll 6
    for (int p = 0; p < P; ++p) {
        vFloat w = exp_of((vFloat(dst_reg[32 * p + V]) - vFloat(dst_reg[32 * STATS + 31])) * SCALE);
        dst_reg[32 * STATS + D + p] = w;
        dst_reg[32 * STATS + 30] = vFloat(dst_reg[32 * STATS + 30]) + w * vFloat(dst_reg[32 * p + V + 1]);
    }
    dst_reg[32 * STATS + D + P] = ckernel::sfpu::sfpu_reciprocal<false>(dst_reg[32 * STATS + 30]);
}

template <int P>
void weights() {
    row_weights<P, 0, 0>();
#ifdef ATTN_TWO_ROWS
    row_weights<P, 2, 8>();
#endif
}

// Dest 0..P-1: output tile i of every partial, Dest 6: the gate's pre-activation of tile i. Into Dest 0, rows 0..3:
// the gated, normalized output, rounded to bfloat16.
template <int P, int V, int D>
void combine_rows() {
#pragma GCC unroll 4
    for (int k = 0; k < 4; ++k) {
        const int v = V + ROW_VECTORS[k];
        vFloat acc = vFloat(dst_reg[v]) * vFloat(dst_reg[32 * STATS + D + 0]);
#pragma GCC unroll 5
        for (int p = 1; p < P; ++p) {
            acc = acc + vFloat(dst_reg[32 * p + v]) * vFloat(dst_reg[32 * STATS + D + p]);
        }
        dst_reg[v] = acc * vFloat(dst_reg[32 * STATS + D + P]);
    }
#pragma GCC unroll 4
    for (int k = 0; k < 4; ++k) {
        const int v = V + ROW_VECTORS[k];
        vFloat sigmoid = ckernel::sfpu::sfpu_reciprocal<false>(exp_of(-vFloat(dst_reg[32 * SINK + v])) + 1.0f);
        dst_reg[v] = round_bf16(vFloat(dst_reg[v]) * sigmoid);
    }
}
template <int P>
void combine() {
    combine_rows<P, 0, 0>();
#ifdef ATTN_TWO_ROWS
    combine_rows<P, 2, 8>();
#endif
}
}  // namespace
#define SFPU(function) MATH((_llk_math_eltwise_unary_sfpu_params_(function, 0, VectorMode::RC_custom)))
#else
#define SFPU(function)
#endif

namespace {
template <int C>
void scores_to_probabilities() {
    SFPU(softmax<C>);
}

void softmax_of(uint32_t count) {
    switch (count) {
        case 1: scores_to_probabilities<1>(); break;
        case 2: scores_to_probabilities<2>(); break;
        case 3: scores_to_probabilities<3>(); break;
        case 4: scores_to_probabilities<4>(); break;
        case 5: scores_to_probabilities<5>(); break;
        case 6: scores_to_probabilities<6>(); break;
        default: scores_to_probabilities<7>(); break;
    }
}

template <int P>
void weigh() {
    SFPU(weights<P>);
}

template <int P>
void combine_partials() {
    SFPU(combine<P>);
}

void weights_of(uint32_t partials) {
    switch (partials) {
        case 1: weigh<1>(); break;
        case 2: weigh<2>(); break;
        case 3: weigh<3>(); break;
        case 4: weigh<4>(); break;
        case 5: weigh<5>(); break;
        default: weigh<6>(); break;
    }
}

void combine_of(uint32_t partials) {
    switch (partials) {
        case 1: combine_partials<1>(); break;
        case 2: combine_partials<2>(); break;
        case 3: combine_partials<3>(); break;
        case 4: combine_partials<4>(); break;
        case 5: combine_partials<5>(); break;
        default: combine_partials<6>(); break;
    }
}

// Hand Dest to the packer for `tiles` tiles from Dest `first` into `cb`, and take it back without clearing it.
inline void pack_keep(uint32_t first, uint32_t tiles, uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb);
#ifdef ATTN_TWO_ROWS
    const uint32_t reserved = cb == CB_P ? MAX_TILES : tiles;
#else
    const uint32_t reserved = tiles;
#endif
    cb_reserve_back(cb, reserved);
    for (uint32_t i = 0; i < tiles; ++i) {
        pack_tile(first + i, cb);
    }
    cb_push_back(cb, reserved);
    PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>()));
    tile_regs_acquire();
}

// This chunk's partial: four output tiles and the statistics tile, float32; Dest is released (cleared).
inline void send_partial() {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_O);
    cb_reserve_back(CB_O, HD_TILES);
    for (uint32_t i = 0; i < HD_TILES; ++i) {
        pack_tile(i, CB_O);
    }
    cb_push_back(CB_O, HD_TILES);
    cb_reserve_back(CB_ML, 1);
    pack_tile(STATS, CB_ML);
    cb_push_back(CB_ML, 1);
    tile_regs_release();
}
}  // namespace

void kernel_main() {
    const bool lead = get_arg_val<uint32_t>(0) == 0;
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_T, CB_SH, CB_WIN);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));

#ifdef ATTN_TWO_ROWS
    uint32_t passes = 1;
    for (uint32_t phase = 0; phase < passes; ++phase) {
#endif
    cb_wait_front(CB_INFO, 1);
    const uint32_t count = read_tile_value(CB_INFO, 0, 0);
    const uint32_t mask_first = read_tile_value(CB_INFO, 0, 1);
    const uint32_t mask_last = read_tile_value(CB_INFO, 0, 2);
    const uint32_t partials = read_tile_value(CB_INFO, 0, 3);
#ifdef ATTN_TWO_ROWS
    passes = read_tile_value(CB_INFO, 0, 4);
#endif
#ifdef ATTN_WINDOW_RETAIN
    const bool retain = read_tile_value(CB_INFO, 0, 5);
#endif
    cb_pop_front(CB_INFO, 1);

#ifdef ATTN_KEEP_PANELS
    // Spare workers on a short window emit no neutral padding partials.
    // Worker zero always has at least one real tile.
    if (count == 0) {
#ifdef ATTN_TWO_ROWS
        // At a panel boundary the second query can activate another worker.
        // Drain its next descriptor even when this phase has no partial.
        continue;
#else
        return;
#endif
    }
#endif
    if (count == 0) {
        tile_regs_acquire();
        SFPU(empty_partial);
        send_partial();
    } else {
        cb_wait_front(CB_Q, HD_TILES);
        cb_wait_front(CB_R, 1);
        if (mask_first || mask_last) {
            cb_wait_front(CB_E0, 1);
        }
#ifndef ATTN_TABLE_SHIFTS
        cb_wait_front(CB_SH, 2);                                     // the position's shift tiles, for every chunk
#endif
        const uint32_t chunks = (count + MAX_TILES - 1) / MAX_TILES;
        for (uint32_t c = 0; c < chunks; ++c) {
            const uint32_t n = count - c * MAX_TILES < MAX_TILES ? count - c * MAX_TILES : MAX_TILES;
            const uint32_t here_first = c == 0 ? mask_first : 0, here_last = c + 1 == chunks ? mask_last : 0;

#ifndef ATTN_TABLE_SHIFTS
            // ---- the windows of the reversed table, exact (0/1 shift tiles); with ATTN_TABLE_SHIFTS the reader
            // hands them over (read.cpp)
            cb_wait_front(CB_T, n + 1);
            reconfig_data_format<SrcOrder::Reverse>(CB_T, CB_SH);
            matmul_init(CB_T, CB_SH, 0);
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                matmul_tiles(CB_T, CB_SH, j, 0, j);
                matmul_tiles(CB_T, CB_SH, j + 1, 1, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_WIN);
            cb_reserve_back(CB_WIN, n);
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, CB_WIN);
            }
            cb_push_back(CB_WIN, n);
            tile_regs_release();
            cb_pop_front(CB_T, n + 1);
#endif

            // ---- the scores: keys, relative bias, mask rows
#ifdef ATTN_TWO_ROWS
            constexpr uint32_t reserved = MAX_TILES;
#else
            const uint32_t reserved = n;
#endif
#ifdef ATTN_WINDOW_RETAIN
            // At the left edge retain the entire first pass in its original
            // order. Both passes still reduce their original 7-tile panels.
            const uint32_t offset = retain ? c * MAX_TILES + phase : 0;
            const uint32_t wait = retain ? (phase ? 0 : (c + 1) * reserved) : reserved;
            // A left shift is 33 tiles followed by 32. Both use five
            // panels, including the padding after the last live key.
            const uint32_t release = retain ? ((phase && c + 1 == chunks) ?
                chunks * reserved : 0) : reserved;
            if (wait) cb_wait_front(CB_K, HD_TILES * wait);
#else
            constexpr uint32_t offset = 0;
            cb_wait_front(CB_K, HD_TILES * reserved);
#endif
            reconfig_data_format<SrcOrder::Reverse>(CB_Q, CB_K);
            matmul_init(CB_Q, CB_K, 1);                               // B transposed: the key tiles are [keys, dims]
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                for (uint32_t i = 0; i < HD_TILES; ++i) {
                    matmul_tiles(CB_Q, CB_K, i, HD_TILES * (offset + j) + i, j);
                }
            }
#ifdef ATTN_WINDOW_RETAIN
            if (phase == 0 && c == 0) cb_wait_front(CB_WIN, ATTN_TABLE_SHIFTS);
            const uint32_t table_at = c * MAX_TILES + (retain ? phase : 0);
#else
            constexpr uint32_t table_at = 0;
            cb_wait_front(CB_WIN, reserved);
#endif
            reconfig_data_format<SrcOrder::Reverse>(CB_R, CB_WIN);
            matmul_init(CB_R, CB_WIN, 0);
            for (uint32_t j = 0; j < n; ++j) {
                matmul_tiles(CB_R, CB_WIN, 0, table_at + j, j);
            }
#ifdef ATTN_TWO_ROWS
            const uint32_t masks = (here_first || here_last) ? 2 : 0;
#else
            const uint32_t masks = here_first + here_last;
#endif
            if (masks) {
                cb_wait_front(CB_MASK, masks);
                reconfig_data_format<SrcOrder::Reverse>(CB_E0, CB_MASK);
                matmul_init(CB_E0, CB_MASK, 0);
                if (here_first) {
                    matmul_tiles(CB_E0, CB_MASK, 0, 0, 0);
                }
                if (here_last) {
                    matmul_tiles(CB_E0, CB_MASK, 0, here_first, n - 1);
                }
            }
            softmax_of(n);
            pack_keep(0, n, CB_P);                                    // P out; the statistics stay in Dest 7
#ifdef ATTN_WINDOW_RETAIN
            if (release) cb_pop_front(CB_K, HD_TILES * release);
#else
            cb_pop_front(CB_K, HD_TILES * reserved);
#endif
#ifdef ATTN_WINDOW_RETAIN
            if (phase + 1 == passes && c + 1 == chunks) cb_pop_front(CB_WIN, ATTN_TABLE_SHIFTS);
#else
            cb_pop_front(CB_WIN, reserved);
#endif
            if (masks) {
                cb_pop_front(CB_MASK, masks);
            }

            // ---- the values
            SFPU(clear_output);
            cb_wait_front(CB_P, reserved);
#ifdef ATTN_WINDOW_RETAIN
            if (wait) cb_wait_front(CB_V, HD_TILES * wait);
#else
            cb_wait_front(CB_V, HD_TILES * reserved);
#endif
            reconfig_data_format<SrcOrder::Reverse>(CB_P, CB_V);
            matmul_init(CB_P, CB_V, 0);
            for (uint32_t j = 0; j < n; ++j) {
                for (uint32_t i = 0; i < HD_TILES; ++i) {
                    matmul_tiles(CB_P, CB_V, j, HD_TILES * (offset + j) + i, i);
                }
            }
            cb_pop_front(CB_P, reserved);
#ifdef ATTN_WINDOW_RETAIN
            if (release) cb_pop_front(CB_V, HD_TILES * release);
#else
            cb_pop_front(CB_V, HD_TILES * reserved);
#endif
            send_partial();
        }
#ifndef ATTN_TABLE_SHIFTS
        cb_pop_front(CB_SH, 2);
#endif
        cb_pop_front(CB_Q, HD_TILES);
        cb_pop_front(CB_R, 1);
        if (mask_first || mask_last) {
            cb_pop_front(CB_E0, 1);
        }
    }

    if (!lead) {
#ifdef ATTN_TWO_ROWS
        continue;
#else
        return;
#endif
    }
    // ---- worker (g, 0): the partials of head g (write.cpp gathers them), the sink, the gate
#ifdef ATTN_TWO_ROWS
    constexpr uint32_t panel = 5 * ATTN_TWO_ROWS;
#else
    const uint32_t panel = 5 * partials;
#endif
    cb_wait_front(CB_RECV, panel);
    cb_wait_front(CB_SINK, 1);
    cb_wait_front(CB_GATE, HD_TILES);
    reconfig_data_format_srca(CB_RECV);
    copy_init(CB_RECV);
    tile_regs_acquire();
    for (uint32_t p = 0; p < partials; ++p) {
        copy_tile(CB_RECV, 5 * p + 4, p);
    }
    copy_tile(CB_SINK, 0, SINK);
    weights_of(partials);
    for (uint32_t i = 0; i < HD_TILES; ++i) {
        for (uint32_t p = 0; p < partials; ++p) {
            copy_tile(CB_RECV, 5 * p + i, p);
        }
        copy_tile(CB_GATE, i, SINK);
        combine_of(partials);
        if (i + 1 < HD_TILES) {
            pack_keep(0, 1, CB_OUT);                                  // the weights stay in Dest 7
        } else {
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_OUT);
            cb_reserve_back(CB_OUT, 1);
            pack_tile(0, CB_OUT);
            cb_push_back(CB_OUT, 1);
            tile_regs_release();
        }
    }
    cb_pop_front(CB_RECV, panel);
    cb_pop_front(CB_SINK, 1);
    cb_pop_front(CB_GATE, HD_TILES);
#ifdef ATTN_TWO_ROWS
    }
#endif
}
