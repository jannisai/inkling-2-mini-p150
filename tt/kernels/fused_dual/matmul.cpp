// SPDX-License-Identifier: MIT
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "../range_dual/activation_order.hpp"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#if INK_STREAM_INPUT
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#endif
#ifdef FUSED_SWIGLU
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#endif
#ifndef INK_PREFETCH
#define INK_PREFETCH 0
#endif
// INK_PROBE (INKLING_EXPERT_PROBE, measurement only: expert_compute_probe.py; the results are wrong on purpose):
// 1 no SwiGLU (the gate tiles are copied out), 2 no products, 3 no tilize, 4 none of the three. The circular buffers
// are waited for, popped and pushed as always, so the data movement is the served one.
#ifndef INK_PROBE
#define INK_PROBE 0
#endif
#if INK_DIRECT_ACTIVATION && defined(TRISC_MATH)
#include "ckernel_sfpu_tanh.h"
#include "ckernel_sfpu_sigmoid.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace {
#if INK_TANH_RATIONAL
// Minimax-like reweighted least squares for tanh(x)/x in [0, 9.125].
// Evaluate even polynomials for numerator and denominator in parallel.
// The zero and saturation limits do not need exponent handling.
sfpi_inline sfpi::vFloat capped_tanh(sfpi::vFloat x) {
    using namespace sfpi;
    const vFloat z = x * x;
    vFloat p = 1.3149407167572526e-08f;
    vFloat q = 7.692812710207974e-07f;
    p = p * z + 2.0461819226470003e-05f;
    q = q * z + 0.0003271031952933213f;
    p = p * z + 0.003486672918216408f;
    q = q * z + 0.02584309718481645f;
    p = p * z + 0.13373529164003725f;
    q = q * z + 0.46706843038143453f;
    p = p * z + 1.0f;
    q = q * z + 1.0f;
    vFloat a = approx_recip(q);
    vFloat diff = -q * a + 1.0f;
    a = a * diff + a;
    p = x * p;
    vFloat y = p * a;
#if INK_TANH_RATIONAL == 1
    diff = -q * y + p;
    y = a * diff + y;
#endif
    v_if (abs(x) > 9.125f) {
        y = copysgn(vFloat(1.0f), x);
    }
    v_endif;
    return y;
}
#else
sfpi_inline sfpi::vFloat capped_tanh(sfpi::vFloat x) {
    return ckernel::sfpu::_sfpu_tanh_fp32_accurate_(x);
}
#endif
#ifdef INK_GATE_IDENTITY
// For t = tanh(g/4), sigmoid(g) = (1+t)^2 / (2*(1+t*t)).
// Expressing the whole product in t saves a third transcendental
// operation and the second copy of g. This changes FP32 rounding.
#if INK_GATE_IDENTITY >= 4
// Let tanh(x) = p/q with odd p and even q. For the gate term,
// 4*t*sigmoid(4*x) = 2*p*(p+q)^2 / (q*(q*q+p*p)).
// This form uses one reciprocal and has no subtraction at a small gate.
template <bool Gate>
sfpi_inline sfpi::vFloat ratio_clip(sfpi::vFloat x) {
    using namespace sfpi;
#if INK_GATE_IDENTITY == 5 || INK_GATE_IDENTITY == 7
    constexpr float edge = 6.5f;
#else
    constexpr float edge = 5.5f;
#endif
    v_if (abs(x) > edge) { x = copysgn(vFloat(edge), x); } v_endif;
    const vFloat z = x*x;
#if INK_GATE_IDENTITY == 5 || INK_GATE_IDENTITY == 7
    vFloat p = 4.273012391733e-06f;
    vFloat q = 1.501688985169e-04f;
    p = p*z + 0.00234858072827f;
    q = q*z + 0.02140553879719f;
    p = p*z + 0.1238239648302f;
    q = q*z + 0.4571532703323f;
#else
    vFloat q = 6.028309794059e-05f;
    vFloat p = 0.001576038642858f;
    q = q*z + 0.01796486013229f;
    p = p*z + 0.1157540765684f;
    q = q*z + 0.4490618294710f;
#endif
    p = p*z + 1.0f;
    q = q*z + 1.0f;
    p *= x;
    if constexpr (Gate) {
        const vFloat sum = p+q;
        const vFloat norm = q*q+p*p;
        q *= norm;
        p = (p+p)*(sum*sum);
    }
    vFloat r = approx_recip(q);
    const vFloat e = -q*r + 1.0f;
    r = e*r + r;
    vFloat y = p*r;
#if INK_GATE_IDENTITY == 6 || INK_GATE_IDENTITY == 7
    const vFloat residual = -q*y + p;
    y = r*residual + y;
#endif
    return y;
}
#endif
template <int Tiles>
void apply_gate_identity() {
    using namespace sfpi;
    for (int j = 0; j < 32 * Tiles; ++j) {
#if INK_GATE_IDENTITY >= 4
        dst_reg[0] = ratio_clip<true>(vFloat(dst_reg[0])*0.25f);
        const vFloat u = ratio_clip<false>(vFloat(dst_reg[64])*0.04f)*25.0f;
#else
        const vFloat t = capped_tanh(vFloat(dst_reg[0]) * 0.25f);
        vFloat denom = t * t + 1.0f;
        vFloat recip = approx_recip(denom);
        const vFloat error = -denom * recip + 1.0f;
        recip = recip * error + recip;
#if INK_GATE_IDENTITY == 3
        vFloat gate = t * recip + 0.5f;
        gate *= t * 4.0f;
#else
        vFloat a = 1.0f + t;
        vFloat num = a * a;
        num *= t + t;
        vFloat gate = num * recip;
        const vFloat remainder = -denom * gate + num;
        gate = recip * remainder + gate;
#endif
        // Complete the first expression before the second tanh. This
        // limits register pressure inside the high precision routine.
        dst_reg[0] = gate;
        const vFloat u = capped_tanh(vFloat(dst_reg[64]) * 0.04f) * 25.0f;
#endif
        dst_reg[0] = vFloat(dst_reg[0]) * u;
        dst_reg++;
    }
}
#endif
// The 3-tile register group has two copies of g followed by u. Keep
// TT's precise functions with their own constants. The first pass scales
// and saturates the two operands. The second combines the untouched g
// with both saturated tiles in the same order as the standard operations.
void limit_pair() {
    using sfpi::vFloat;
    using sfpi::dst_reg;
    for (int j=0; j<32; ++j) {
        vFloat x = vFloat(dst_reg[0]) * 0.25f;
        dst_reg[0] = capped_tanh(x) * 4.0f;
        vFloat y = vFloat(dst_reg[64]) * 0.04f;
        dst_reg[64] = capped_tanh(y) * 25.0f;
        dst_reg++;
    }
}

void finish_pair() {
    using sfpi::vFloat;
    using sfpi::dst_reg;
    for (int j=0; j<32; ++j) {
        vFloat g = ckernel::sfpu::_sfpu_sigmoid_<true>(vFloat(dst_reg[32]));
        vFloat activated = vFloat(dst_reg[0]) * g;
        dst_reg[0] = activated * vFloat(dst_reg[64]);
        dst_reg++;
    }
}
}
#endif

void kernel_main() {
    constexpr uint32_t kt = get_compile_time_arg_val(0), strip = get_compile_time_arg_val(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,2);
#ifdef COUNT_CB
    cb_wait_front(COUNT_CB,1);
    const uint32_t count=read_tile_value(COUNT_CB,0,0);
    cb_pop_front(COUNT_CB,1);
#else
    const uint32_t count=get_arg_val<uint32_t>(0);
#endif
    constexpr uint32_t group=get_compile_time_arg_val(2);
#ifdef INK_BANK_PAIRS
    static_assert(strip==18 && kt==72 && group==3);
#endif
    matmul_block_init(0,1,0,group,1,1);
#if INK_PREFETCH
    // A run's weights stay at the front for all of its blocks (range_dual/reader.cpp hands them over at its first).
    cb_wait_front(12,1);
#endif
    for(uint32_t i=0;i<count;++i) {
#if INK_PREFETCH
        if(read_tile_value(12,0,i)) {
            if(i) { cb_pop_front(1,kt/2*strip); cb_pop_front(5,kt/2*strip); }
            cb_wait_front(1,kt/2*strip); cb_wait_front(5,kt/2*strip);
        }
#endif
#if INK_STREAM_INPUT
#if INK_PROBE == 3 || INK_PROBE == 4
        cb_wait_front(9,kt); cb_pop_front(9,kt); cb_reserve_back(0,kt); cb_push_back(0,kt);
#else
        compute_kernel_lib::tilize<kt,9,0>(1);
        reconfig_data_format(1,0);
        matmul_block_init(0,1,0,group,1,1);
#endif
#endif
#if INK_PREFETCH || defined(INK_GATE_SPAN)
        cb_wait_front(0,kt); cb_reserve_back(4,strip);
#else
        cb_wait_front(0,kt); cb_wait_front(1,kt/2*strip); cb_wait_front(5,kt/2*strip); cb_reserve_back(4,strip);
#endif
        pack_reconfig_data_format(4);
        for(uint32_t start=0;start<strip;start+=group) {
#ifdef INK_GATE_SPAN
            constexpr uint32_t subtiles = group * INK_GATE_SPAN;
            constexpr uint32_t slot = subtiles * (kt/2);
            if (start % subtiles == 0) {
                cb_wait_front(1,slot);
                cb_wait_front(5,slot);
            }
#endif
            tile_regs_acquire();
#if INK_PROBE != 2 && INK_PROBE != 4
#ifdef INK_BANK_PAIRS
#ifdef INK_GATE_SPAN
            const uint32_t w=(start%subtiles)*(kt/2);
#else
            const uint32_t w=start*(kt/2);
#endif
            for (uint32_t k=0; k<kt/2; ++k)
                matmul_block(0,1,ink_activation_tile<kt>(k),w+k*3,0,0,3,1,1);
            for (uint32_t k=0; k<kt/2; ++k)
                matmul_block(0,5,ink_activation_tile<kt>(k+kt/2),w+k*3,0,0,3,1,1);
#else
            for(uint32_t k=0;k<kt/2;++k)
                matmul_block(0,1,ink_activation_tile<kt>(k),k*strip+start,0,0,group,1,1);
            for(uint32_t k=0;k<kt/2;++k)
                matmul_block(0,5,ink_activation_tile<kt>(k+kt/2),k*strip+start,0,0,group,1,1);
#endif
#endif
            tile_regs_commit(); tile_regs_wait();
            for(uint32_t j=0;j<group;++j) pack_tile(j,4);
            tile_regs_release();
#ifdef INK_GATE_SPAN
            if ((start+group)%subtiles == 0) {
                cb_pop_front(1,slot);
                cb_pop_front(5,slot);
            }
#endif
        }
#if defined(INK_GATE_EARLY) && !defined(INK_GATE_SPAN)
        // The SFPU consumes only the intermediate BF16 results. Return
        // both weight halves once the last matrix input has been read.
        cb_pop_front(1,kt/2*strip);
        cb_pop_front(5,kt/2*strip);
#endif
        cb_push_back(4,strip); cb_wait_front(4,strip);
        reconfig_data_format_srca(4); copy_init(4);
        pack_reconfig_data_format(2); cb_reserve_back(2,strip/2);
        // A pair uses six FP32 destination tiles. Apply each SFPU operation to
        // both rows before switching instructions, preserving the rounding sequence.
#if INK_GATE_PAIR || defined(INK_TWO_ACTIVATIONS)
        constexpr uint32_t batch = 2;
#else
        constexpr uint32_t batch = 1;
#endif
#if INK_PROBE == 1 || INK_PROBE == 4
        for (uint32_t j=0; j<strip/2; ++j) {
            tile_regs_acquire(); copy_tile(4,j,0); tile_regs_commit(); tile_regs_wait();
            pack_tile(0,2); tile_regs_release();
        }
        if (false)
#endif
        for (uint32_t j=0; j<strip/2; j+=batch) {
            const uint32_t live = (j+batch <= strip/2) ? batch : 1;
            tile_regs_acquire();
            for (uint32_t i=0; i<live; ++i) {
#ifdef INK_GATE_SPAN
                // An output alternates banks. Each bank stores three
                // columns in each pair of panels, in their original order.
                const auto idx=[](uint32_t n) { return (n/6)*6 + (n%2)*3 + (n%6)/2; };
                const uint32_t g=idx(j+i), u=idx(j+i+9);
#elif defined(INK_BANK_PAIRS)
                // Local pairs are interleaved, but the original SRAM buffer
                // is bank-major. A bank has nine output tiles in total.
                const uint32_t g = ((j+i)%2)*9 + (j+i)/2;
                const uint32_t u = ((j+i+9)%2)*9 + (j+i+9)/2;
#else
                const uint32_t g = j+i, u = j+i+strip/2;
#endif
#ifdef INK_TWO_ACTIVATIONS
                // A half-Dest holds both gate rows followed by both up rows.
                // The identity kernel reads the up operand at +64 vectors.
                copy_tile(4,g,i);
                copy_tile(4,u,i+2);
#else
                copy_tile(4,g,3*i);
#ifndef INK_GATE_IDENTITY
                copy_tile(4,g,3*i+1);
#endif
                copy_tile(4,u,3*i+2);
#endif
            }
#ifdef INK_TWO_ACTIVATIONS
            tanh_tile_init();
            if (live == 2) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(apply_gate_identity<2>, 0, VectorMode::RC_custom)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(apply_gate_identity<1>, 0, VectorMode::RC_custom)));
            }
#elif INK_DIRECT_ACTIVATION
            tanh_tile_init();
            for (uint32_t i=0; i<live; ++i) {
#ifdef INK_GATE_IDENTITY
                MATH((_llk_math_eltwise_unary_sfpu_params_(apply_gate_identity<1>, 3*i, VectorMode::RC_custom)));
            }
#else
                MATH((_llk_math_eltwise_unary_sfpu_params_(limit_pair, 3*i, VectorMode::RC_custom)));
            }
            sigmoid_tile_init();
            for (uint32_t i=0; i<live; ++i) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(finish_pair, 3*i, VectorMode::RC_custom)));
            }
#endif
#else
            binop_with_scalar_tile_init();
            for (uint32_t i=0; i<live; ++i) {
                mul_unary_tile(3*i,0x3e800000);
                mul_unary_tile(3*i+2,0x3d23d70a);
            }
            tanh_tile_init();
            for (uint32_t i=0; i<live; ++i) { tanh_tile(3*i); tanh_tile(3*i+2); }
            sigmoid_tile_init();
            for (uint32_t i=0; i<live; ++i) sigmoid_tile(3*i+1);
            binop_with_scalar_tile_init();
            for (uint32_t i=0; i<live; ++i) {
                mul_unary_tile(3*i,0x40800000);
                mul_unary_tile(3*i+2,0x41c80000);
            }
            mul_binary_tile_init();
            for (uint32_t i=0; i<live; ++i) {
                mul_binary_tile(3*i,3*i+1,3*i);
                mul_binary_tile(3*i,3*i+2,3*i);
            }
#endif
            tile_regs_commit(); tile_regs_wait();
#ifdef INK_TWO_ACTIVATIONS
            for (uint32_t i=0; i<live; ++i) pack_tile(i,2);
#else
            for (uint32_t i=0; i<live; ++i) pack_tile(3*i,2);
#endif
            tile_regs_release();
        }
        cb_push_back(2,strip/2); cb_pop_front(4,strip);
#if INK_PREFETCH || defined(INK_GATE_EARLY)
        reconfig_data_format(1,0); matmul_block_init(0,1,0,group,1,1); cb_pop_front(0,kt);
#else
        reconfig_data_format(1,0); matmul_block_init(0,1,0,group,1,1); cb_pop_front(0,kt); cb_pop_front(1,kt/2*strip); cb_pop_front(5,kt/2*strip);
#endif
    }
#if INK_PREFETCH
    if(count) { cb_pop_front(1,kt/2*strip); cb_pop_front(5,kt/2*strip); }
    cb_pop_front(12,1);
#endif
}
