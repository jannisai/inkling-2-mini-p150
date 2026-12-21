// SPDX-License-Identifier: MIT
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_binary_sfpu_macros.h"
#endif

namespace {
#ifdef TRISC_MATH
constexpr uint32_t vectors_per_face = 8;
#ifdef SUM_COLS
constexpr uint32_t live_vectors = 8;
#else
constexpr uint32_t live_vectors = 4;
#endif

// The two tiles in Dest have four faces each. The same vector lane always
// represents the same output column across the eight faces.
void weight_faces(uint32_t, uint32_t, uint32_t, const uint32_t* gain_bits) {
    using namespace sfpi;
    for (uint32_t e = 0; e < 8; ++e) {
        const vFloat gain = __builtin_bit_cast(float, gain_bits[e]);
        for (uint32_t v = 0; v < live_vectors; ++v) {
            const uint32_t index = e * vectors_per_face + v;
            const vFloat x = dst_reg[index];
            dst_reg[index] = x * gain;
        }
    }
}

void sum_faces(uint32_t, uint32_t, uint32_t) {
    using namespace sfpi;
    for (uint32_t v = 0; v < live_vectors; ++v) {
        vFloat total = dst_reg[v];
        for (uint32_t e = 1; e < 8; ++e) {
            const vFloat term = dst_reg[e * vectors_per_face + v];
            total = total + term;
        }
        dst_reg[v] = total;
    }
}
#endif
}

#ifdef INK_SUM_COMMON
#include "../worker_range.hpp"
#endif

void kernel_main() {
    static_assert(DST_ACCUM_MODE, "The ordered sum uses FP32 products.");
#ifdef INK_SUM_COMMON
    const auto range = InkWorkerRange::current();
    const uint32_t columns = range.stop - range.first;
#else
    const uint32_t columns = get_arg_val<uint32_t>(0);
#endif
    compute_kernel_hw_startup(0, 2);
    copy_init(0);
    binop_with_scalar_tile_init();
    cb_wait_front(1, 1);
    uint32_t gain_bits[8];
    for (uint32_t e = 0; e < 8; ++e) gain_bits[e] = read_tile_value(1, 0, e);
    for (uint32_t column = 0; column < columns; ++column) {
        cb_wait_front(0, 2);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        copy_tile(0, 1, 1);
        // Separate Dest store and reload preserves the ordinary rounded multiply
        // followed by ordered additions, including at cancellation boundaries.
        MATH((_llk_math_eltwise_binary_sfpu_params_(weight_faces, 0, 0, 0, VectorMode::None, gain_bits)));
        MATH((_llk_math_eltwise_binary_sfpu_params_(sum_faces, 0, 0, 0, VectorMode::None)));
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(2, 1);
        pack_tile(0, 2);
        tile_regs_release();
        cb_push_back(2, 1);
        cb_pop_front(0, 2);
    }
    cb_pop_front(1, 1);
}
