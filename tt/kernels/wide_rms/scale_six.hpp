// SPDX-License-Identifier: MIT
#pragma once
namespace {
using sfpi::vFloat;
using sfpi::dst_reg;
// Six channel tiles, one copy of the row gains and one panel of all six
// channel weights fill the eight FP32 destination registers. Preserve the
// two FP32 multiplies before the BF16 pack.
void scale_six() {
#pragma GCC unroll 32
    for (int i = 0; i < 32; ++i) {
        const int w = 224 + (i & 9);
        const vFloat inv = dst_reg[192+i];
        dst_reg[i]     = (vFloat(dst_reg[i])     * inv) * vFloat(dst_reg[w]);
        dst_reg[32+i]  = (vFloat(dst_reg[32+i])  * inv) * vFloat(dst_reg[w+2]);
        dst_reg[64+i]  = (vFloat(dst_reg[64+i])  * inv) * vFloat(dst_reg[w+4]);
        dst_reg[96+i]  = (vFloat(dst_reg[96+i])  * inv) * vFloat(dst_reg[w+6]);
        dst_reg[128+i] = (vFloat(dst_reg[128+i]) * inv) * vFloat(dst_reg[w+16]);
        dst_reg[160+i] = (vFloat(dst_reg[160+i]) * inv) * vFloat(dst_reg[w+18]);
    }
}
}
