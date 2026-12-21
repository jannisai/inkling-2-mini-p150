// SPDX-License-Identifier: MIT
//
// attn_full compute: worker (g, s) of the full attention of one decode row. See attn_full.py for what is computed
// and read.cpp for the operands. Original to this repository, derived from our attn_row compute kernel: a worker
// merges its chunks into one running partial (as flash decoding does), so its key range can be any length.
//
// Per chunk of at most 7 key tiles (Dest holds 7 score tiles and the statistics tile; the shift tiles SH0, SH1 of
// the position arrive once):
//   window   unless the chunk is far: Dest[j] = T[a+j] @ SH0 + T[a+j+1] @ SH1, the reversed table's columns
//            E-1-pos+32j+c (zero where there is no column), packed as float32 tiles
//   scores   Dest[j] = Q @ K[j]^T + R @ WIN[j] (not on a far chunk) [+ ONES @ MASK on the last key tile]
//            rows 0..2: z of the three heads of g over the 32 keys of tile j
//   merge    on the SFPU, with the running m, l of the chunks before (statistics tile, Dest 7)
//            m' = max(m, max z), a = exp(scale (m - m')), p = exp(scale (z - m')), l' = a l + sum p
//   values   Dest[0..3] = a O + P @ V: the running output O of the chunks before, rescaled, plus this chunk's
// Between chunks O and the statistics wait in CB_ORUN and CB_MLRUN (float32). After the last chunk they are this
// worker's partial, which write.cpp (attn_row's writer) hands to worker (g, 0); a worker without key tiles sends an
// empty partial. Worker (g, 0) then combines the S partials of its head with the sink, normalizes, applies the gate
// and rounds to bfloat16, as attn_row does:
//   m_f = max(m_p, sink), w_p = exp(scale (m_p - m_f)), l_f = sum w_p l_p + exp(scale (sink - m_f))
//   out = round_bf16( (sum w_p O_p) / l_f * sigmoid(gate_pre) )
//
// ATTN_TWO_ROWS adds heads in rows 4..6, offset by two SFPU vectors.
// Each query has its own (m, l), scaling and normalization. Both reduce
// the same six logical key partitions in the original order.
//
// Compile-time args: 0 relative extent E, 1 float32 bits of the attention scale, 2 MAX_TILES (7)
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
#include "split.hpp"

namespace {
constexpr uint32_t CB_Q = 0, CB_R = 1, CB_K = 2, CB_V = 3, CB_T = 4, CB_SH = 5, CB_WIN = 6, CB_MASK = 7, CB_E0 = 8;
constexpr uint32_t CB_P = 9, CB_O = 10, CB_ML = 11, CB_RECV = 12, CB_SINK = 13, CB_GATE = 14, CB_OUT = 15;
constexpr uint32_t CB_INFO = 16, CB_ORUN = 19, CB_MLRUN = 20;
constexpr uint32_t EXTENT = get_compile_time_arg_val(0);
constexpr uint32_t MAX_TILES = get_compile_time_arg_val(2);
constexpr uint32_t STATS = 7, SINK = 6, HD_TILES = 4;
static_assert(MAX_TILES == 7, "attn_full: Dest holds 7 score tiles beside the statistics tile");
static_assert(DST_ACCUM_MODE, "attn_full: fp32_dest_acc_en must be set");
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

// The statistics of no keys yet: m = -1e30 (every weight against it is zero), l = 0.
void start_statistics() {
    dst_reg[32 * STATS + 0] = -1.0e30f;
    dst_reg[32 * STATS + 1] = 0.0f;
#ifdef ATTN_TWO_ROWS
    dst_reg[32 * STATS + 2] = -1.0e30f;
    dst_reg[32 * STATS + 3] = 0.0f;
#endif
}

// Convert scores to probabilities in place. V and V + 1 hold m and l.
// Use A for rescaling the previous output and A + 1 for the local sum.
template <int C, int V, int A>
void merge_rows() {
    vFloat m = dst_reg[32 * STATS + V];
#pragma GCC unroll 28
    for (int i = 0; i < 4 * C; ++i) {
        m = sfpi::max(m, vFloat(dst_reg[32 * (i / 4) + V + ROW_VECTORS[i % 4]]));
    }
    m = row_max(m);
    dst_reg[32 * STATS + A] = exp_of((vFloat(dst_reg[32 * STATS + V]) - m) * SCALE);
    dst_reg[32 * STATS + V] = m;
    dst_reg[32 * STATS + A + 1] = 0.0f;
#pragma GCC unroll 28
    for (int i = 0; i < 4 * C; ++i) {
        const int v = 32 * (i / 4) + V + ROW_VECTORS[i % 4];
        vFloat p = exp_of((vFloat(dst_reg[v]) - vFloat(dst_reg[32 * STATS + V])) * SCALE);
        dst_reg[v] = p;
        dst_reg[32 * STATS + A + 1] = vFloat(dst_reg[32 * STATS + A + 1]) + p;
    }
    dst_reg[32 * STATS + V + 1] =
        vFloat(dst_reg[32 * STATS + V + 1]) * vFloat(dst_reg[32 * STATS + A]) + row_sum(dst_reg[32 * STATS + A + 1]);
}

template <int C>
void merge() {
#ifdef ATTN_TWO_ROWS
    merge_rows<C, 0, 4>();
    merge_rows<C, 2, 6>();
#else
    merge_rows<C, 0, 2>();
#endif
}

// Rows 0..3 of Dest 0..3 to zero, before the values accumulate there.
template <int V>
void clear_rows() {
#pragma GCC unroll 16
    for (int i = 0; i < 16; ++i) {
        dst_reg[32 * (i / 4) + V + ROW_VECTORS[i % 4]] = 0.0f;
    }
}

// Rows 0..3 of the running output in Dest 0..3 times the factor a (statistics vector 2).
template <int V, int A>
void rescale_rows() {
#pragma GCC unroll 16
    for (int i = 0; i < 16; ++i) {
        const int v = 32 * (i / 4) + V + ROW_VECTORS[i % 4];
        dst_reg[v] = vFloat(dst_reg[v]) * vFloat(dst_reg[32 * STATS + A]);
    }
}

void clear_output() {
    clear_rows<0>();
#ifdef ATTN_TWO_ROWS
    clear_rows<2>();
#endif
}

void rescale_output() {
#ifdef ATTN_TWO_ROWS
    rescale_rows<0, 4>();
    rescale_rows<2, 6>();
#else
    rescale_rows<0, 2>();
#endif
}

// A worker without keys: an empty partial (its weight becomes zero).
void empty_partial() {
    clear_output();
    start_statistics();
}

// Dest 0..P-1 contains partial statistics and Dest 6 holds the sink.
// Record P weights at vector D in Dest 7, followed by the reciprocal sum.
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

// Dest 0..P-1: output tile i of every partial, Dest 6: the gate's pre-activation of tile i. Into Dest 0:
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
void merge_chunk() {
    SFPU(merge<C>);
}

void merge_of(uint32_t count) {
    switch (count) {
        case 1: merge_chunk<1>(); break;
        case 2: merge_chunk<2>(); break;
        case 3: merge_chunk<3>(); break;
        case 4: merge_chunk<4>(); break;
        case 5: merge_chunk<5>(); break;
        case 6: merge_chunk<6>(); break;
        default: merge_chunk<7>(); break;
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
    const uint32_t reserved = cb == CB_P ? attn_full::panel(tiles, MAX_TILES) : tiles;
    cb_reserve_back(cb, reserved);
    for (uint32_t i = 0; i < tiles; ++i) {
        pack_tile(first + i, cb);
    }
    cb_push_back(cb, reserved);
    PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>()));
    tile_regs_acquire();
}

// The running output (Dest 0..3) and statistics (Dest 7) to `out` and `stats`, float32; Dest is released (cleared).
inline void pack_partial(uint32_t out, uint32_t stats) {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(out);
    cb_reserve_back(out, HD_TILES);
    for (uint32_t i = 0; i < HD_TILES; ++i) {
        pack_tile(i, out);
    }
    cb_push_back(out, HD_TILES);
    cb_reserve_back(stats, 1);
    pack_tile(STATS, stats);
    cb_push_back(stats, 1);
    tile_regs_release();
}
}  // namespace

void kernel_main() {
    const bool lead = get_arg_val<uint32_t>(0) == 0;
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_T, CB_SH, CB_WIN);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));

    cb_wait_front(CB_INFO, 1);
    const uint32_t total = read_tile_value(CB_INFO, 0, 0);
    const uint32_t mask_last = read_tile_value(CB_INFO, 0, 2);
    const uint32_t partials = read_tile_value(CB_INFO, 0, 3);
    const int32_t pos = static_cast<int32_t>(read_tile_value(CB_INFO, 0, 5));
#ifdef ATTN_FIXED_PARTS
    const uint32_t slot = read_tile_value(CB_INFO, 0, 1);
    const uint32_t local_parts = read_tile_value(CB_INFO, 0, 6);
#else
    const uint32_t first = read_tile_value(CB_INFO, 0, 4);
    constexpr uint32_t local_parts = 1;
#endif
    cb_pop_front(CB_INFO, 1);

    if (total > 0) {
        cb_wait_front(CB_Q, HD_TILES);
        cb_wait_front(CB_R, 1);
        if (mask_last) {
            cb_wait_front(CB_E0, 1);
        }
#ifndef ATTN_TABLE_SHIFTS
        cb_wait_front(CB_SH, 2);                                     // the position's shift tiles, for every chunk
#endif
    }
    // Compute each logical reduction independently. Only the final slot owns the future mask.
    for (uint32_t k = 0; k < local_parts; ++k) {
#ifdef ATTN_FIXED_PARTS
        const auto part = attn_full::share(attn_full::tiles(pos), slot + k, ATTN_FIXED_PARTS);
        const uint32_t first = part.first, count = part.count;
        const bool last = mask_last && slot + k + 1 == ATTN_FIXED_PARTS;
#else
        const uint32_t count = total;
        const bool last = mask_last;
#endif
        if (count == 0) {
            tile_regs_acquire();
            SFPU(empty_partial);
            pack_partial(CB_O, CB_ML);
            continue;
        }
        const uint32_t chunks = attn_full::chunks(count, MAX_TILES);
        for (uint32_t c = 0; c < chunks; ++c) {
            const uint32_t start = first + c * MAX_TILES;
            const uint32_t n = count - c * MAX_TILES < MAX_TILES ? count - c * MAX_TILES : MAX_TILES;
            const uint32_t reserved = attn_full::panel(n, MAX_TILES);
            const bool far = attn_full::far(pos, start, n, EXTENT);
            const bool here_last = last && c + 1 == chunks;

#ifndef ATTN_TABLE_SHIFTS
            // ---- the windows of the reversed table, exact (0/1 shift tiles); with ATTN_TABLE_SHIFTS the reader
            // hands them over (read.cpp)
            if (!far) {
                cb_wait_front(CB_T, reserved + 1);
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
                cb_reserve_back(CB_WIN, reserved);
                for (uint32_t j = 0; j < n; ++j) {
                    pack_tile(j, CB_WIN);
                }
                cb_push_back(CB_WIN, reserved);
                tile_regs_release();
                cb_pop_front(CB_T, reserved + 1);
            }
#endif

            // ---- the scores: keys, relative bias, future mask
            cb_wait_front(CB_K, HD_TILES * reserved);
            reconfig_data_format<SrcOrder::Reverse>(CB_Q, CB_K);
            matmul_init(CB_Q, CB_K, 1);                               // B transposed: the key tiles are [keys, dims]
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                for (uint32_t i = 0; i < HD_TILES; ++i) {
                    matmul_tiles(CB_Q, CB_K, i, HD_TILES * j + i, j);
                }
            }
            if (!far) {
                cb_wait_front(CB_WIN, reserved);
                reconfig_data_format<SrcOrder::Reverse>(CB_R, CB_WIN);
                matmul_init(CB_R, CB_WIN, 0);
                for (uint32_t j = 0; j < n; ++j) {
                    matmul_tiles(CB_R, CB_WIN, 0, j, j);
                }
            }
            if (here_last) {
                cb_wait_front(CB_MASK, 1);
                reconfig_data_format<SrcOrder::Reverse>(CB_E0, CB_MASK);
                matmul_init(CB_E0, CB_MASK, 0);
                matmul_tiles(CB_E0, CB_MASK, 0, 0, n - 1);
            }

            // ---- the running statistics, then the probabilities against the new maximum
            if (c == 0) {
                SFPU(start_statistics);
            } else {
                cb_wait_front(CB_MLRUN, 1);
                reconfig_data_format_srca(CB_MLRUN);
                copy_init(CB_MLRUN);
                copy_tile(CB_MLRUN, 0, STATS);
                cb_pop_front(CB_MLRUN, 1);
            }
            merge_of(n);
            pack_keep(0, n, CB_P);                                    // P out; the statistics stay in Dest 7
            cb_pop_front(CB_K, HD_TILES * reserved);
            if (!far) {
                cb_pop_front(CB_WIN, reserved);
            }
            if (here_last) {
                cb_pop_front(CB_MASK, 1);
            }

            // ---- the values onto the running output, rescaled
            if (c == 0) {
                SFPU(clear_output);
            } else {
                cb_wait_front(CB_ORUN, HD_TILES);
                reconfig_data_format_srca(CB_ORUN);
                copy_init(CB_ORUN);
                for (uint32_t i = 0; i < HD_TILES; ++i) {
                    copy_tile(CB_ORUN, i, i);
                }
                cb_pop_front(CB_ORUN, HD_TILES);
                SFPU(rescale_output);
            }
            cb_wait_front(CB_P, reserved);
            cb_wait_front(CB_V, HD_TILES * reserved);
            reconfig_data_format<SrcOrder::Reverse>(CB_P, CB_V);
            matmul_init(CB_P, CB_V, 0);
            for (uint32_t j = 0; j < n; ++j) {
                for (uint32_t i = 0; i < HD_TILES; ++i) {
                    matmul_tiles(CB_P, CB_V, j, HD_TILES * j + i, i);
                }
            }
            cb_pop_front(CB_P, reserved);
            cb_pop_front(CB_V, HD_TILES * reserved);
            if (c + 1 < chunks) {
                pack_partial(CB_ORUN, CB_MLRUN);                     // waits for the next chunk
            } else {
                pack_partial(CB_O, CB_ML);                           // this worker's partial
            }
        }
    }
    if (total > 0) {
#ifndef ATTN_TABLE_SHIFTS
        cb_pop_front(CB_SH, 2);
#endif
        cb_pop_front(CB_Q, HD_TILES);
        cb_pop_front(CB_R, 1);
        if (mask_last) {
            cb_pop_front(CB_E0, 1);
        }
    }

    if (!lead) {
        return;
    }
    // ---- worker (g, 0): the partials of head g (write.cpp gathers them), the sink, the gate
    cb_wait_front(CB_RECV, 5 * partials);
    cb_wait_front(CB_SINK, 1);
    cb_wait_front(CB_GATE, HD_TILES);
    reconfig_data_format_srca(CB_RECV);
    copy_init(CB_RECV);
    tile_regs_acquire();
    for (uint32_t p = 0; p < partials; ++p) {
        copy_tile(CB_RECV, 5 * p + 4, p);
    }
    copy_tile(CB_SINK, 0, SINK);
#ifdef ATTN_TWO_ROWS
    weigh<6>();
#else
    weights_of(partials);
#endif
    for (uint32_t i = 0; i < HD_TILES; ++i) {
        for (uint32_t p = 0; p < partials; ++p) {
            copy_tile(CB_RECV, 5 * p + i, p);
        }
        copy_tile(CB_GATE, i, SINK);
#ifdef ATTN_TWO_ROWS
        combine_partials<6>();
#else
        combine_of(partials);
#endif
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
    cb_pop_front(CB_RECV, 5 * partials);
    cb_pop_front(CB_SINK, 1);
    cb_pop_front(CB_GATE, HD_TILES);
}
