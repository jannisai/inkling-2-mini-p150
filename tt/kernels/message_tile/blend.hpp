// SPDX-License-Identifier: MIT
#pragma once
#include "ckernel_sfpu_tanh.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace {
using sfpi::vFloat;
using sfpi::dst_reg;

void blend_strip() {
    for (int j=0; j<32; ++j) {
        // The two products must round independently before the subtraction
        // and addition. An explicit multiply-add with zero prevents SFPI
        // from contracting either product with its consumer.
        vFloat h = dst_reg[64];
        vFloat f = ckernel::sfpu::_sfpu_tanh_fp32_accurate_(dst_reg[0]);
        vFloat fh = __builtin_rvtt_sfpmad(f.get(),h.get(),sfpi::vFloat(0.f).get(),sfpi::SFPMAD_MOD1_OFFSET_NONE);
        dst_reg[0] = h - fh;
        vFloat t = ckernel::sfpu::_sfpu_tanh_fp32_accurate_(dst_reg[32]);
        vFloat m = dst_reg[96];
        vFloat tm = __builtin_rvtt_sfpmad(t.get(),m.get(),sfpi::vFloat(0.f).get(),sfpi::SFPMAD_MOD1_OFFSET_NONE);
        dst_reg[0] = vFloat(dst_reg[0]) + tm;
        dst_reg++;
    }
}
}
