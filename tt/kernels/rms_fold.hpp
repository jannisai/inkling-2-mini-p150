// SPDX-License-Identifier: MIT
#pragma once
#if defined(RMS_TRIPLES) && defined(TRISC_MATH)
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace {
// Slot zero holds the exact left fold over columns. The three following
// tiles are consecutive columns of this input row. The first iteration
// seeds the sum from the first square rather than a cleared destination.
template <bool First>
inline void sum_three() {
    using sfpi::dst_reg;
    using sfpi::vFloat;
#pragma GCC unroll 32
    for (int i=0; i<32; ++i) {
        vFloat x = dst_reg[32+i];
        vFloat y = dst_reg[64+i];
        vFloat z = dst_reg[96+i];
        // Force a distinct FP32 multiply before each add. Taking the
        // magnitude of an already nonnegative square is exact.
        vFloat s = sfpi::abs(x*x);
        if constexpr (!First) s = vFloat(dst_reg[i]) + s;
        s = s + sfpi::abs(y*y);
        s = s + sfpi::abs(z*z);
        dst_reg[i] = s;
    }
}
} // namespace
#endif


#ifdef RMS_TRIPLES
// A row covers 72 tiles. A stripe shorter than the row asks the reader
// for the next span only when the previous span has been consumed.
template <uint32_t cb, uint32_t cols, uint32_t stripe=cols>
inline void fold_square_triples() {
    static_assert(cols == 72 && stripe % 3 == 0);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for(uint32_t i=0;i<cols;i+=3) {
        if constexpr (stripe < cols) {
            if (i && i % stripe == 0) cb_wait_front(cb, i + stripe);
        }
        copy_tile(cb,i,1);
        copy_tile(cb,i+1,2);
        copy_tile(cb,i+2,3);
        if(i == 0) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(sum_three<true>,0,VectorMode::RC_custom)));
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_params_(sum_three<false>,0,VectorMode::RC_custom)));
        }
    }
}
#endif
