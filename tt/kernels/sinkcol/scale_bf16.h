// SPDX-License-Identifier: MIT
//
// Integer-only float32 multiply and float32 -> bfloat16 rounding, for a data-movement kernel (the RISC-V cores that
// run those have no floating-point unit, and the two dozen values of a sink row do not justify a compute kernel).
// Both round to nearest, ties to even: the result is what torch computes for (x.float() * k).bfloat16().
//
// Plain C++ on uint32_t / uint64_t with constant shifts only, so the same header compiles for native checks.

#pragma once

#include <cstdint>

namespace sinkcol {

// Product of two float32 values given as bit patterns, rounded to nearest even.
// Operands that are zero or subnormal give a signed zero, and so does a result below the normal range (the values
// here are projection outputs times a constant near 11: neither case occurs, both are defined anyway).
// A result above the normal range gives infinity. NaN and infinity operands are not handled.
inline uint32_t mul_f32(uint32_t a, uint32_t b) {
    const uint32_t sign = (a ^ b) & 0x80000000u;
    const uint32_t ea = (a >> 23) & 0xffu;
    const uint32_t eb = (b >> 23) & 0xffu;
    if (ea == 0 || eb == 0) {
        return sign;
    }
    const uint32_t ma = (a & 0x7fffffu) | 0x800000u;  // 24 bits, leading one explicit
    const uint32_t mb = (b & 0x7fffffu) | 0x800000u;
    const uint64_t p = static_cast<uint64_t>(ma) * mb;  // in [2^46, 2^48)
    const uint32_t hi = static_cast<uint32_t>(p >> 32);  // bits 47..32
    const uint32_t lo = static_cast<uint32_t>(p);
    int32_t e = static_cast<int32_t>(ea) + static_cast<int32_t>(eb) - 127;
    uint32_t mant, rem, half;
    if (hi & 0x8000u) {  // product in [2^47, 2^48): keep bits 47..24
        mant = (hi << 8) | (lo >> 24);
        rem = lo & 0xffffffu;
        half = 0x800000u;
        e += 1;
    } else {  // product in [2^46, 2^47): keep bits 46..23
        mant = (hi << 9) | (lo >> 23);
        rem = lo & 0x7fffffu;
        half = 0x400000u;
    }
    if (rem > half || (rem == half && (mant & 1u))) {
        mant += 1;
        if (mant == 0x1000000u) {
            mant = 0x800000u;
            e += 1;
        }
    }
    if (e >= 255) {
        return sign | 0x7f800000u;
    }
    if (e <= 0) {
        return sign;
    }
    return sign | (static_cast<uint32_t>(e) << 23) | (mant & 0x7fffffu);
}

// float32 bit pattern -> bfloat16 bit pattern (the upper half), rounded to nearest even. The carry of the
// rounding runs into the exponent, which is the correct result when the mantissa overflows.
inline uint16_t to_bf16(uint32_t x) {
    return static_cast<uint16_t>((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}

}  // namespace sinkcol
