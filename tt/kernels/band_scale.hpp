// SPDX-License-Identifier: MIT
#pragma once

// A four-row band in face 0 occupies two 32-lane SFPU vectors. Only those
// values are communicated. Keep TT's FP32 mul/add/rsqrt calls in order,
// but execute one vector when the consumer reads only element zero.
namespace inkling_scale {
template <int TILE, int VECTORS>
inline void inverse_rms(uint32_t inv_len, uint32_t eps) {
    static_assert(VECTORS == 1 || VECTORS == 2);
    binop_with_scalar_tile_init();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar,
         (APPROX, MUL_UNARY, VECTORS, DST_ACCUM_MODE), TILE, VectorMode::RC_custom, inv_len));
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar,
         (APPROX, ADD_UNARY, VECTORS, DST_ACCUM_MODE), TILE, VectorMode::RC_custom, eps));
    rsqrt_tile_init();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt,
         (APPROX, VECTORS, DST_ACCUM_MODE, false), TILE, VectorMode::RC_custom));
}
}  // namespace inkling_scale
