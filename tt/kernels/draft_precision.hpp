// SPDX-License-Identifier: MIT
#pragma once
#include "sfpi.h"

namespace draft_precision {
using namespace sfpi;
sfpi_inline vFloat bf(vFloat x) {
    vInt odd = as<vInt>(as<vUInt>(x) >> 16) & 1;
    return as<vFloat>((as<vInt>(x) + 0x7fff + odd) & 0xffff0000);
}

// The Blackhole BF16 adder rounds its aligned argument at ten
// fraction bits, then the sum at seven. In units of the FP32
// result this moves the midpoint by 4096 at equal exponent,
// 2048 at a carry, 8192 at a borrow. In subtraction the tie
// belongs on the other side. Deeper cancellation is exact.
sfpi_inline vFloat bf_sum(vFloat base, vFloat adjust) {
    vFloat sum = base + adjust;
    vInt hi = as<vInt>(base) & 0x7f800000;
    vInt exp_adj = as<vInt>(adjust) & 0x7f800000;
    v_if (exp_adj > hi) { hi = exp_adj; } v_endif;
    vInt exp_sum = as<vInt>(sum) & 0x7f800000;
    vInt offset = 0x9000;
    v_if (exp_sum > hi) { offset = 0x8800; } v_endif;
    v_if (exp_sum < hi) { offset = 0xa000; } v_endif;
    v_if ((as<vInt>(base) ^ as<vInt>(adjust)) < 0) { offset = offset - 1; } v_endif;
    return as<vFloat>((as<vInt>(sum)+offset) & 0xffff0000);
}
}  // namespace draft_precision
