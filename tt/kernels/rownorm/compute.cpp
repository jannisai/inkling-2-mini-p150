// SPDX-License-Identifier: MIT
//
// rownorm compute: y = x * rsqrt(mean(x^2) + eps) [* w] for one row, as a single device program.
//
// Why this is exact where ttnn.rms_norm is not: every value stays in Dest as float32 and all arithmetic runs
// on the SFPU. Inputs are unpacked straight into Dest (the launcher sets UnpackToDestFp32 on the input CBs
// and fp32_dest_acc_en), so nothing passes through the SrcA/SrcB registers, which hold fewer mantissa bits.
//
// The row arrives dense: n = ceil(D/1024) full tiles (3 for D=2304), zero padded (see reader.cpp).
//
// Stage A, one Dest section holding all n tiles:
//   square each tile in place, sum over everything (row reduce across the n tiles, then column reduce of
//   tile 0, which leaves the total in element [0,0]), then *1/D, +eps, rsqrt on that tile. The tile is
//   packed to cb_stat and element 0 is read back as a 32-bit scalar.
// Stage B, per tile:
//   x * scalar (the scalar is an SFPU immediate, which broadcasts it for free), then * w, packed to cb_out.
//
// Same arithmetic order as the reference chain in tt/attention/operations.py:
//   mul(mul(x, rsqrt(add(mean(mul(x, x)), eps))), w)
// with two differences that are below float32 resolution of the result: the summation order, and the mean
// taken as sum * (1/D) with 1/D rounded to float32.
//
// Written against tt-metal main 4e703b1 (2026-11-26), from tt-metal's own headers only. Names that are
// recent on main and may differ on an older checkout: compute_kernel_hw_startup, copy_init, and
// sfpu_reduce with ReduceDim::REDUCE_ROW for Float32.
//
// Compile-time args: 0 cb_x, 1 cb_w, 2 cb_stat, 3 cb_out, 4 n dense tiles, 5 bits of float32(1/D),
//                    6 bits of float32(eps)
// Defines:           ROWNORM_WEIGHTED (optional), ROWNORM_IO_ONLY (profiling, see below)

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#ifdef INKLING_BAND_SCALE
#include "../band_scale.hpp"
#endif
#include "api/compute/pack.h"
#ifdef ROWNORM_KEEP_DEST
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/sfpu_binary_bcast.h"
#endif
#include "api/compute/reg_api.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_stat = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t n_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t inv_len_bits = get_compile_time_arg_val(5);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(6);

    // Stage A keeps all n tiles in one float32 Dest section (4 tiles in half-sync mode).
    static_assert(n_tiles >= 1 && n_tiles <= 4, "rownorm: row needs more than 4 dense tiles");
    static_assert(DST_ACCUM_MODE, "rownorm: fp32_dest_acc_en must be set");

#ifdef ROWNORM_WEIGHTED
    compute_kernel_hw_startup(cb_x, cb_w, cb_out);
#else
    compute_kernel_hw_startup(cb_x, cb_out);
#endif
    copy_init(cb_x);

#ifdef ROWNORM_IO_ONLY
    // Profiling variant (unweighted only): no arithmetic, each dense tile goes cb_x -> Dest -> cb_out unchanged.
    // Its traced cost is launch + gather + scatter + one unpack/pack per tile; the difference to the full kernel
    // is the arithmetic. The output must equal the input bit for bit, which also checks that the float32
    // unpack-to-Dest and pack path is transparent.
    cb_wait_front(cb_x, n_tiles);
    for (uint32_t t = 0; t < n_tiles; ++t) {
        tile_regs_acquire();
        copy_tile(cb_x, t, 0);
#ifdef ROWNORM_BF16
        // Match TTNN typecast at BF16 midpoints before the packer narrows Dest.
        typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
        typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(0);
#endif
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 1);
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
    cb_pop_front(cb_x, n_tiles);
    return;
#endif

    // ---- Stage A: scalar = rsqrt(sum(x^2) / D + eps) ----------------------------------------------------
    cb_wait_front(cb_x, n_tiles);

    tile_regs_acquire();
    for (uint32_t t = 0; t < n_tiles; ++t) {
        copy_tile(cb_x, t, t);
    }

    mul_binary_tile_init();
    for (uint32_t t = 0; t < n_tiles; ++t) {
        mul_binary_tile(t, t, t);
    }

    // One init serves both reduces; no other SFPU init may run between it and the second reduce.
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    // Row sums of the n-tile block land in column 0 of tile 0 (one value per tile row).
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0, n_tiles, 1);
    // Column sums of tile 0 land in its row 0, so element [0,0] is the sum over the whole block. The other
    // elements of the tile hold partial results and are never read.
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(0);

#ifdef INKLING_BAND_SCALE
    inkling_scale::inverse_rms<0, 1>(inv_len_bits, eps_bits);
#else
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_len_bits);
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
#endif

#ifdef ROWNORM_KEEP_DEST
    static_assert(n_tiles <= 3, "One FP32 tile register is reserved for the scale");
    // Broadcast the scalar at Dest[0][0,0] to every lane of register 1.
    fill_tile_init();
    fill_tile(1, 1.0f);
    fill_tile(2, 0.0f);
    sfpu_normalize_bcast_scalar_init();
    sfpu_normalize_bcast_scalar(1, 2, 0);
#ifdef ROWNORM_WEIGHTED
    cb_wait_front(cb_w, n_tiles);
#endif
    constexpr uint32_t output_registers[] = {0, 2, 3};
    for (uint32_t t = 0; t < n_tiles; ++t) {
        const uint32_t dst = output_registers[t];
        copy_tile(cb_x, t, dst);
        mul_binary_tile_init();
        mul_binary_tile(dst, 1, dst);
#ifdef ROWNORM_WEIGHTED
        // Until the last tile, the final output register is still available as a
        // temporary. On the last tile the scale is dead and register 1 is free.
        const uint32_t wt = t + 1 == n_tiles ? 1 : output_registers[n_tiles-1];
        copy_tile(cb_w, t, wt);
        mul_binary_tile(dst, wt, dst);
#endif
#ifdef ROWNORM_BF16
        typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
        typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(dst);
#endif
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_out, n_tiles);
    for (uint32_t t = 0; t < n_tiles; ++t) {
        pack_tile(output_registers[t], cb_out);
    }
    tile_regs_release();
    cb_push_back(cb_out, n_tiles);
#else
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_stat, 1);
#ifdef ROWNORM_BF16
    pack_reconfig_data_format(cb_stat);
#endif
    pack_tile(0, cb_stat);
    tile_regs_release();
    cb_push_back(cb_stat, 1);

    cb_wait_front(cb_stat, 1);
    const uint32_t scale_bits = read_tile_value(cb_stat, 0, 0);
    cb_pop_front(cb_stat, 1);

#ifdef ROWNORM_BF16
    pack_reconfig_data_format(cb_out);
#endif

    // ---- Stage B: y = x * scalar [* w] ------------------------------------------------------------------
#ifdef ROWNORM_WEIGHTED
    cb_wait_front(cb_w, n_tiles);
#endif
    for (uint32_t t = 0; t < n_tiles; ++t) {
        tile_regs_acquire();
        copy_tile(cb_x, t, 0);
#ifdef ROWNORM_WEIGHTED
        copy_tile(cb_w, t, 1);
#endif
        binop_with_scalar_tile_init();
        mul_unary_tile(0, scale_bits);
#ifdef ROWNORM_WEIGHTED
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
#endif
#ifdef ROWNORM_BF16
        // Match TTNN typecast at BF16 midpoints before the packer narrows Dest.
        typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
        typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(0);
#endif
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 1);
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }

#endif
    cb_pop_front(cb_x, n_tiles);
#ifdef ROWNORM_WEIGHTED
    cb_pop_front(cb_w, n_tiles);
#endif
}
