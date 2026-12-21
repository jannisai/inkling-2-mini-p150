// SPDX-License-Identifier: MIT
//
// row_tail compute: the row chain behind a decode projection on one shard of the row, float32 on the SFPU.
//
//   res  = x*t0 + s0*t1 + s1*t2 + s2*t3 [+ skip]         short convolution with the residual folded in
//   n    = res * rsqrt(mean(res^2) + 1e-6)                the residual states' norm
//   p    = softmax(q . [n, e_0 .. e_{E-1}])               q arrives scaled by 1/sqrt(D)
//   m    = p_0 n + sum p_k e_k                            the residual mix
//   h    = m * rsqrt(mean(m^2) + eps) * w                 (FINAL) the norm in front of the next projection
//   u    = m * rsqrt(mean(m^2) + eps)                     (UNIT) the mix as a message gate's controller reads it
//
// The row is cut into `shards` equal spans, one per worker. A span is SLOTS SFPU loads (32 values each) and
// every operand of a worker lies in one full-sync float32 Dest: 8 tiles, two vectors per tile at slots 0 and 12
// of the tile, 8 spare slots behind them for scalars. A scalar is kept "broadcast": the same value in all 32
// lanes of a slot, so it multiplies a vector like any other operand and no value travels through the RISC-V.
//
// The sums over the whole row (res^2, the dot products with q, m^2) need all workers: each folds its own lanes
// to totals, the data-movement kernels carry the totals slot to worker 0, which adds them, finishes the scalar
// arithmetic and sends the results back (write.cpp, read.cpp). Dest is never cleared between those steps.
//
// Vector places (slot = 32 * tile + 0 or 12):
//   tile 0  X -> res      , (n)          tile 4  SKIP -> m -> h , Q -> (u)
//   tile 1  S1            , S2           tile 5  E0             , E1
//   tile 2  T0            , T1           tile 6  E2             , E3
//   tile 3  T2            , T3           tile 7  W              , S0
// Scalars: tile 7 slots 24..26 (totals out), tile 1 slots 24..31 after a copy from worker 0 (coefficients in),
// tile 7 second vector's first slots as scratch on worker 0 after S0 has been used.
//
// Compile-time args: 0 shards, 1 entries E (0..4), 2 bits of float32(1/D), 3 bits of float32(eps)
// Runtime args:      0 rank of this worker
// Defines:           TAIL_SKIP, TAIL_FINAL or TAIL_UNIT, TAIL_NORMALIZED, TAIL_BF16 (h rounded to bfloat16 before
//                    the pack)

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

namespace {
constexpr uint32_t CB_IN = 0, CB_STAT = 1, CB_RECV = 2, CB_COEFOUT = 3, CB_COEF = 4, CB_RES = 5, CB_H = 6;
constexpr int SLOTS = 12;                         // SFPU loads per vector: 384 values
constexpr int X = 0, NORMALIZED = 12, S1 = 32, S2 = 44, T0 = 64, T1 = 76, T2 = 96, T3 = 108;
constexpr int SKIP = 128, Q = 140, E0 = 160, W = 224, S0 = 236;
constexpr int M = SKIP;
constexpr int TOTALS = 248;                       // tile 7, slots 24..26: what this worker sends
constexpr int RECEIVED = 32;                      // tile 1: worker r's totals at slots 4r .. 4r+2
constexpr int COEFFICIENT = 56;                   // tile 1, slots 24..: p_0 * inv, p_1 .., then INVERSE, FINAL_INVERSE
constexpr int INVERSE = 61, FINAL_INVERSE = 62;
constexpr int SCRATCH = S0, TOP = 8;              // worker 0, after the convolution: scores, their maximum
}  // namespace

#if defined(TAIL_FINAL) || defined(TAIL_UNIT)
#define TAIL_SECOND 1                             // a second sum over the row: the norm of the mix
#endif
#if defined(TAIL_FINAL) && defined(TAIL_UNIT)
#error "row_tail: the mix goes through the weighted norm (TAIL_FINAL) or keeps its unit form beside it (TAIL_UNIT)"
#endif

#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_sqrt.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace {
using sfpi::dst_reg;
using sfpi::vFloat;

// Every lane becomes the sum of the 8 lanes of its row.
sfpi_inline vFloat row_sums(vFloat v) {
    vFloat r = sfpi::subvec_shflror1(v);
    r = sfpi::subvec_shflror1(r);
    r = sfpi::subvec_shflror1(r);
    r = sfpi::subvec_shflror1(r);
    v = v + r;
    r = sfpi::subvec_shflror1(v);
    r = sfpi::subvec_shflror1(r);
    v = v + r;
    r = sfpi::subvec_shflror1(v);
    return v + r;
}

// Row 0 of the result: the total of a; row 1: the total of b. Each in every lane of its row.
sfpi_inline vFloat totals(vFloat a, vFloat b) {
    a = row_sums(a);
    b = row_sums(b);
    vFloat c = 0.0f, d = 0.0f;
    sfpi::subvec_transp(a, b, c, d);
    return (a + b) + (c + d);
}

// Rows 0 and 1 of v as two values that fill all lanes.
sfpi_inline void spread(vFloat v, vFloat& first, vFloat& second) {
    vFloat c = v, d = v;
    first = v;
    second = v;
    sfpi::subvec_transp(first, second, c, d);
}

sfpi_inline vFloat rsqrt(vFloat x) { return ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(x); }

// bfloat16 keeps the upper 16 bits; round to nearest, ties to even, as the typecast kernel does.
sfpi_inline vFloat round_bf16(vFloat x) {
    sfpi::vInt bits = sfpi::as<sfpi::vInt>(x);
    sfpi::vInt odd = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 16) & 1;
    bits = bits + 0x7fff;
    bits = bits + odd;
    bits = bits & 0xffff0000;
    return sfpi::as<vFloat>(bits);
}

// The convolution with its residual, in place of x; the partial sums of res^2 and q.res, of q.e_k.
template <int ENTRIES>
inline void convolve() {
    vFloat square = 0.0f, score = 0.0f;
#pragma GCC unroll 12
    for (int d = 0; d < SLOTS; ++d) {
        vFloat res = vFloat(dst_reg[X + d]) * vFloat(dst_reg[T0 + d]);
        res = res + vFloat(dst_reg[S0 + d]) * vFloat(dst_reg[T1 + d]);
        res = res + vFloat(dst_reg[S1 + d]) * vFloat(dst_reg[T2 + d]);
        res = res + vFloat(dst_reg[S2 + d]) * vFloat(dst_reg[T3 + d]);
#ifdef TAIL_SKIP
        res = res + vFloat(dst_reg[SKIP + d]);
#endif
        dst_reg[X + d] = res;
        square = square + res * res;
        score = score + res * vFloat(dst_reg[Q + d]);
    }
    dst_reg[TOTALS] = totals(score, square);
    for (int pair = 0; pair < 2; ++pair) {
        if (2 * pair >= ENTRIES) {
            break;
        }
        vFloat first = 0.0f, second = 0.0f;
#pragma GCC unroll 12
        for (int d = 0; d < SLOTS; ++d) {
            vFloat q = dst_reg[Q + d];
            first = first + q * vFloat(dst_reg[E0 + 32 * pair + d]);
            if (2 * pair + 1 < ENTRIES) {
                second = second + q * vFloat(dst_reg[E0 + 32 * pair + 12 + d]);
            }
        }
        dst_reg[TOTALS + 1 + pair] = totals(first, second);
    }
}

// Worker 0: add the workers' totals, then the scalars every worker needs for the mix.
template <int SHARDS, int ENTRIES, uint32_t INV_LEN>
inline void weigh() {
    vFloat sum = dst_reg[RECEIVED];
    for (int r = 1; r < SHARDS; ++r) {
        sum = sum + vFloat(dst_reg[RECEIVED + 4 * r]);
    }
    vFloat score, inverse;
    spread(sum, score, inverse);                               // q.res and the sum of res^2
    inverse = rsqrt(inverse * sfpi::as<vFloat>(sfpi::vUInt(INV_LEN)) + 1e-6f);
    dst_reg[INVERSE] = inverse;
    score = score * inverse;
    dst_reg[SCRATCH] = score;
    vFloat top = score;
    for (int pair = 0; 2 * pair < ENTRIES; ++pair) {
        vFloat both = dst_reg[RECEIVED + 1 + pair];
        for (int r = 1; r < SHARDS; ++r) {
            both = both + vFloat(dst_reg[RECEIVED + 4 * r + 1 + pair]);
        }
        vFloat first, second;
        spread(both, first, second);
        dst_reg[SCRATCH + 1 + 2 * pair] = first;
        top = sfpi::max(top, first);
        if (2 * pair + 1 < ENTRIES) {
            dst_reg[SCRATCH + 2 + 2 * pair] = second;
            top = sfpi::max(top, second);
        }
    }
    // The exponential needs most of the SFPU's registers: keep nothing else alive across it.
    dst_reg[SCRATCH + TOP] = top;
    for (int k = 0; k <= ENTRIES; ++k) {
        vFloat shifted = vFloat(dst_reg[SCRATCH + k]) - vFloat(dst_reg[SCRATCH + TOP]);
        dst_reg[SCRATCH + k] = ckernel::sfpu::_sfpu_exp_fp32_accurate_(shifted);
    }
    vFloat mass = dst_reg[SCRATCH];
    for (int k = 1; k <= ENTRIES; ++k) {
        mass = mass + vFloat(dst_reg[SCRATCH + k]);
    }
    mass = rsqrt(mass);
    mass = mass * mass;                                        // 1 / sum
    dst_reg[COEFFICIENT] = vFloat(dst_reg[SCRATCH]) * mass * vFloat(dst_reg[INVERSE]);
    for (int k = 1; k <= ENTRIES; ++k) {
        dst_reg[COEFFICIENT + k] = vFloat(dst_reg[SCRATCH + k]) * mass;
    }
}

// m = p_0 n + sum p_k e_k in place of SKIP, n if asked for, the partial sum of m^2.
template <int ENTRIES>
inline void mix() {
#ifdef TAIL_SECOND
    vFloat square = 0.0f;
#endif
#pragma GCC unroll 12
    for (int d = 0; d < SLOTS; ++d) {
        vFloat res = dst_reg[X + d];
        vFloat m = res * vFloat(dst_reg[COEFFICIENT]);
        for (int k = 0; k < ENTRIES; ++k) {
            m = m + vFloat(dst_reg[E0 + 32 * (k / 2) + 12 * (k % 2) + d]) * vFloat(dst_reg[COEFFICIENT + 1 + k]);
        }
        dst_reg[M + d] = m;
#ifdef TAIL_NORMALIZED
        dst_reg[NORMALIZED + d] = res * vFloat(dst_reg[INVERSE]);
#endif
#ifdef TAIL_SECOND
        square = square + m * m;
#endif
    }
#ifdef TAIL_SECOND
    vFloat zero = 0.0f;
    dst_reg[TOTALS] = totals(square, zero);
#endif
}

// Worker 0: the final norm's scale.
template <int SHARDS, uint32_t INV_LEN, uint32_t EPSILON>
inline void final_scale() {
    vFloat sum = dst_reg[RECEIVED];
    for (int r = 1; r < SHARDS; ++r) {
        sum = sum + vFloat(dst_reg[RECEIVED + 4 * r]);
    }
    vFloat square, unused;
    spread(sum, square, unused);
    dst_reg[FINAL_INVERSE] = rsqrt(square * sfpi::as<vFloat>(sfpi::vUInt(INV_LEN)) + sfpi::as<vFloat>(sfpi::vUInt(EPSILON)));
}

inline void finish() {
#pragma GCC unroll 12
    for (int d = 0; d < SLOTS; ++d) {
        vFloat h = vFloat(dst_reg[M + d]) * vFloat(dst_reg[FINAL_INVERSE]) * vFloat(dst_reg[W + d]);
#ifdef TAIL_BF16
        h = round_bf16(h);
#endif
        dst_reg[M + d] = h;
    }
}

// The mix stays; its unit-RMS form goes where the query was.
inline void unit() {
#pragma GCC unroll 12
    for (int d = 0; d < SLOTS; ++d) {
        dst_reg[Q + d] = vFloat(dst_reg[M + d]) * vFloat(dst_reg[FINAL_INVERSE]);
    }
}
}  // namespace
#define SFPU(function) MATH((_llk_math_eltwise_unary_sfpu_params_(function, 0, VectorMode::RC_custom)))
#else
#define SFPU(function)
#endif

namespace {
// Hand Dest to the packer and take it back without clearing it: the vectors stay.
inline void pack_from(uint32_t tile, uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb, 1);
    pack_tile(tile, cb);
    PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>()));
    cb_push_back(cb, 1);
}

// A tile from worker 0 into Dest tile 1, whose vectors the convolution has used up.
inline void receive(uint32_t cb) {
    cb_wait_front(cb, 1);
    tile_regs_acquire();
    copy_tile(cb, 0, 1);
    cb_pop_front(cb, 1);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t shards = get_compile_time_arg_val(0);
    constexpr uint32_t entries = get_compile_time_arg_val(1);
    constexpr uint32_t inv_len = get_compile_time_arg_val(2);
    constexpr uint32_t eps = get_compile_time_arg_val(3);
    static_assert(shards >= 1 && shards <= 6 && entries <= 4, "row_tail: at most 6 workers and 4 residual states");
    static_assert(DST_ACCUM_MODE, "row_tail: fp32_dest_acc_en must be set");
    const bool leader = get_arg_val<uint32_t>(0) == 0;
    (void)inv_len;
    (void)eps;

    compute_kernel_hw_startup(CB_IN, CB_STAT);
    copy_init(CB_IN);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((ckernel::sfpu::sqrt_init<false>()));

    cb_wait_front(CB_IN, 8);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 8; ++t) {
        copy_tile(CB_IN, t, t);
    }
    SFPU(convolve<entries>);
    pack_from(7, CB_STAT);

    if (leader) {
        receive(CB_RECV);
        SFPU((weigh<shards, entries, inv_len>));
        pack_from(1, CB_COEFOUT);
    }
    receive(CB_COEF);
    SFPU(mix<entries>);

#ifdef TAIL_SECOND
    pack_from(7, CB_STAT);
#ifdef TAIL_EXCHANGE
    // Each shard has all six squared norms in rank order by this point.
    receive(CB_RECV);
    SFPU((final_scale<shards, inv_len, eps>));
#else
    if (leader) {
        receive(CB_RECV);
        SFPU((final_scale<shards, inv_len, eps>));
        pack_from(1, CB_COEFOUT);
    }
    receive(CB_COEF);
#endif
#ifdef TAIL_FINAL
    SFPU(finish);
#else
    SFPU(unit);
#endif
#endif

    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_RES, 1);
    pack_tile(0, CB_RES);
    cb_push_back(CB_RES, 1);
    pack_reconfig_data_format(CB_H);
    cb_reserve_back(CB_H, 1);
    pack_tile(4, CB_H);
    cb_push_back(CB_H, 1);
    tile_regs_release();
    cb_pop_front(CB_IN, 8);
}
