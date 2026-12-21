// SPDX-License-Identifier: MIT
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"

#if defined(TRISC_MATH) && defined(ROUTER_LIVE)
#include "ckernel_sfpu_sigmoid.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

void score_route() {
    using namespace sfpi;
    // The dataflow processor placed the 128 floats in the first
    // four contiguous vectors. The rest of each tile is dead.
#pragma GCC unroll 4
    for (int v = 0; v < 4; ++v) {
        const vFloat p = ckernel::sfpu::_sfpu_sigmoid_<true>(vFloat(dst_reg[v]));
        dst_reg[v] = p;
        dst_reg[32 + v] = p + vFloat(dst_reg[32 + v]);
    }
}
#endif
#if defined(TRISC_MATH) && defined(ROUTE_RESULT)
#include "ckernel_sfpu_recip.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
namespace {
using sfpi::vFloat;
using sfpi::dst_reg;
// Broadcast the normalizer across the eight winners. The selector supplies
// a single 1 at word 64 in its otherwise unused third vector. Masking the
// stock reduction with that vector leaves a single nonzero value. The
// three rounds of shuffles below only add zeros to it.
sfpi_inline vFloat route_row_sum(vFloat v) {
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

void finish_route() {
    vFloat even = dst_reg[32], odd = dst_reg[33];
    vFloat total = vFloat(dst_reg[0]) * vFloat(dst_reg[34]);
    vFloat scale = route_row_sum(total);
    vFloat tiny = __builtin_bit_cast(float, 0x1e3ce508u);
    vFloat denominator = scale + tiny;
    vFloat reciprocal = ckernel::sfpu::sfpu_reciprocal_iter<2>(denominator);

    vFloat boost = __builtin_bit_cast(float, get_compile_time_arg_val(0));
    // With FP32 Dest, TT-LLK division includes Markstein refinement.
    // The sigmoid outputs are bounded and the denominator includes epsilon.
    vFloat qe = even * reciprocal;
    vFloat qo = odd * reciprocal;
    vFloat re = even - qe * denominator;
    vFloat ro = odd - qo * denominator;
    dst_reg[0] = qe + re * reciprocal;
    dst_reg[1] = qo + ro * reciprocal;
    dst_reg[0] = vFloat(dst_reg[0]) * boost;
    dst_reg[1] = vFloat(dst_reg[1]) * boost;
}
}  // namespace
#endif
void emit(uint32_t dest,uint32_t cb) {
    cb_reserve_back(cb,1); pack_tile(dest,cb); cb_push_back(cb,1);
}
void kernel_main() {
    compute_kernel_hw_startup(0,2);
    cb_wait_front(0,1); cb_wait_front(1,1);
    copy_init(0); tile_regs_acquire();
    copy_tile(0,0,0); copy_tile(1,0,1);
    sigmoid_tile_init();
#ifdef ROUTER_LIVE
    MATH((_llk_math_eltwise_unary_sfpu_params_(score_route, 0, VectorMode::RC_custom)));
#else
    sigmoid_tile(0);
    add_binary_tile_init(); add_binary_tile(0,1,1);
#endif
    tile_regs_commit(); tile_regs_wait();
    emit(0,2); emit(1,3); tile_regs_release();
    cb_pop_front(0,1); cb_pop_front(1,1);
    cb_wait_front(4,1); tile_regs_acquire(); copy_tile(4,0,0);
#ifdef ROUTE_RESULT
    copy_tile(4,0,1);
    sfpu_reduce_init<PoolType::SUM,DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW>(0);
    div_binary_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(finish_route, 0, VectorMode::RC_custom)));
#else
    sfpu_reduce_init<PoolType::SUM,DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW>(0);
    binop_with_scalar_tile_init(); add_unary_tile(0,0x1e3ce508u);

    tile_regs_commit(); tile_regs_wait(); emit(0,5); tile_regs_release();
    cb_wait_front(5,1); const uint32_t denominator=read_tile_value(5,0,0); cb_pop_front(5,1);
    tile_regs_acquire(); copy_tile(4,0,0);
    fill_tile_init(); fill_tile_bitcast(1,denominator);
    div_binary_tile_init(); div_binary_tile(0,1,0);
    binop_with_scalar_tile_init(); mul_unary_tile(0,get_compile_time_arg_val(0));
#endif
    tile_regs_commit(); tile_regs_wait(); emit(0,6); tile_regs_release(); cb_pop_front(4,1);
}
