// SPDX-License-Identifier: Apache-2.0
//
// relbias compute: per 32-slot output tile, one matrix product and one pass over the result.
//
//   Dest[0] = A @ B                 FPU, float32 accumulate:
//                                   row h, column t = sum_k R[h,k] * P[k, pos - t]  +  1.0 * (0 or MASK)
//   bfloat16 operands (no define):  Dest[0] = bf16( bf16(Dest[0]) * SCALE )
//                                   SFPU: round to bfloat16 (nearest even), multiply by the float32 scale,
//                                   round again. The products are exact at HiFi4; the first rounding is where
//                                   the reference model rounds the bias, the second is the mask's dtype.
//   float32 operands (RELBIAS_F32): Dest[0] = bf16( Dest[0] * SCALE )
//                                   the arithmetic of the op chain this program replaces: float32 heads into
//                                   the matmul unit, one rounding at the end.
//   pack as bfloat16                the values already are bfloat16 values, so the packer only drops zeros
//
// MASK is chosen by the launcher so that bf16(MASK * SCALE) is exactly the hidden-slot value (-300).
//
// Written against tt-metal main 4e703b1 from tt-metal's own headers and compiled against v0.80.0 as well (the
// release that pins the card's compiler). The matmul calls are those of tt/kernels/rowproj/compute.cpp; the
// rounding pass (a function over the 32 vectors of a Dest tile, run through
// _llk_math_eltwise_binary_sfpu_params_ with VectorMode::None) is the pattern of the reference compute.cpp. Both
// run on this card.
//
// SFPU state. The rounding pass is custom SFPU code, so kernel_main runs the binary SFPU init once, as the reference
// compute.cpp does: it resets the SFPU control register and, on v0.80.0, sets ADDR_MOD_7 to "no increment". The
// SFPU's load and store address Dest through ADDR_MOD_7 (the compiler emits that mode for dst_reg[v]). tt-metal
// main sets the mode at every kernel start (_llk_math_hw_configure_). v0.80.0 does not: there each stock SFPU op
// sets it in its own init, and three pieces of code set an increment and do not set it back: the stock
// approximate exp without input clamping (ckernel_sfpu_exp.h, dest += 2; the attention kernels use it and run
// another SFPU init afterwards) and two experimental LLKs (eltwise_binary_custom, eltwise_mul_scalar_block: 8).
// A kernel that ends on one of them leaves the mode set for the next program on its cores, and without the init
// this pass would then read and write the wrong Dest rows. The matmul LLK programs modes 0..6 and never 7, so
// one init before matmul_block_init holds for every tile.
//
// Compile-time args: 0 cb_a, 1 cb_b, 2 cb_out, 3 output tiles, 4 cores, 5 grid_x, 6 float32 bits of SCALE
// Defines: RELBIAS_F32 (float32 operands). Two more exist for arithmetic checks:
//   RELBIAS_TEST_LEAVE_ADDR_MOD_7   after its work, the kernel leaves ADDR_MOD_7 as that exp sets it (dest += 2)
//   RELBIAS_TEST_NO_SFPU_INIT       the kernel without the init (the form this check is there to reject)

#include "assignment.h"
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"

#ifdef TRISC_MATH
#include "ckernel_sfpu_conversions.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#endif

namespace {
constexpr uint32_t CB_A = get_compile_time_arg_val(0);
constexpr uint32_t CB_B = get_compile_time_arg_val(1);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(2);
constexpr uint32_t N_TILES = get_compile_time_arg_val(3);
constexpr uint32_t N_CORES = get_compile_time_arg_val(4);
constexpr uint32_t GRID_X = get_compile_time_arg_val(5);
static_assert(DST_ACCUM_MODE, "relbias: fp32_dest_acc_en must be set");

#ifdef TRISC_MATH
// The SFPU init below takes a function for an op's own setup (constants); the rounding pass needs none.
void no_further_init() {}

// Dest tile 0 in place. In float32 Dest a tile is 32 vectors (each one parity of four 16-wide rows).
void scale_and_round(uint32_t, uint32_t, uint32_t) {
    using namespace sfpi;
    constexpr float scale = __builtin_bit_cast(float, get_compile_time_arg_val(6));
    for (uint32_t v = 0; v < 32; ++v) {
#ifdef RELBIAS_F32
        vFloat x = dst_reg[v];
#else
        vFloat x = ::float32_to_bf16_rne(vFloat(dst_reg[v]));
#endif
        dst_reg[v] = ::float32_to_bf16_rne(x * scale);
    }
}
#endif
}  // namespace

void kernel_main() {
    const auto job = relbias::assignment(get_absolute_logical_y() * GRID_X + get_absolute_logical_x(), N_CORES);
    const uint32_t task = job.local;
    const uint32_t first = N_TILES * task / N_CORES;
    const uint32_t end = N_TILES * (task + 1) / N_CORES;

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_A, CB_B, CB_OUT);
#ifndef RELBIAS_TEST_NO_SFPU_INIT
    // SFPU control register and ADDR_MOD_7: see "SFPU state" above. The macro and its arguments are the ones the
    // reference compute.cpp uses, which this card's build compiles.
    MATH((SFPU_BINARY_INIT_FN_NO_ARGS(unused, no_further_init)));
#endif
    cb_wait_front(CB_A, 1);
    reconfig_data_format<SrcOrder::Reverse>(CB_A, CB_B);
    // One tile pair per call: A is 1 x 1 tiles, B is 1 x 1, the result is 1 x 1 in Dest (as in rowproj).
    matmul_block_init(CB_A, CB_B, 0, 1, 1, 1);
    for (uint32_t tile = first; tile < end; ++tile) {
        cb_wait_front(CB_B, 1);
        cb_reserve_back(CB_OUT, 1);
        tile_regs_acquire();
        matmul_block(CB_A, CB_B, 0, 0, 0, 0, 1, 1, 1);
        MATH((_llk_math_eltwise_binary_sfpu_params_(scale_and_round, 0, 0, 0, VectorMode::None)));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT);
        pack_tile(0, CB_OUT);
        tile_regs_release();
        cb_push_back(CB_OUT, 1);
        cb_pop_front(CB_B, 1);
    }
    cb_pop_front(CB_A, 1);
#ifdef RELBIAS_TEST_LEAVE_ADDR_MOD_7
    // Test only: ADDR_MOD_7 as the stock approximate exp of v0.80.0 sets it, left for the next program on this core.
    MATH((ckernel::addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ckernel::ADDR_MOD_7)));
#endif
}
