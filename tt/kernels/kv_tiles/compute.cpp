// SPDX-License-Identifier: MIT
//
// kv_tiles compute: per cache tile, the tile as stored with the rows of this step put in, packed in the cache's
// format again. See kv_tiles.py and read.cpp. Original to this repository.
//
//   Dest 0 = the cache tile, Dest 1 = the staging tile (bf16 rows), Dest 2 = the mask (1.0 in those rows); on the
//   SFPU every lane whose mask is set takes the staging value (a move: bit for bit); Dest 0 packs to the cache's
//   format. Values pass the source registers unchanged: bf16 and block-float values fit them.
//
// Runtime args: 0 kind (0 K, 1 V)

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

namespace {
constexpr uint32_t CB_CACHE_K = 0, CB_CACHE_V = 1, CB_STAGE = 2, CB_MASK = 3, CB_OUT_K = 4, CB_OUT_V = 5;
constexpr uint32_t CB_INFO = 6;
}  // namespace

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace {
using sfpi::dst_reg;
using sfpi::vFloat;

void merge_rows() {
#pragma GCC unroll 8
    for (int v = 0; v < 32; ++v) {
        v_if (vFloat(dst_reg[64 + v]) > 0.5f) {
            dst_reg[v] = vFloat(dst_reg[32 + v]);
        }
        v_endif;
    }
}
}  // namespace
#define SFPU(function) MATH((_llk_math_eltwise_unary_sfpu_params_(function, 0, VectorMode::RC_custom)))
#else
#define SFPU(function)
#endif

void kernel_main() {
    const uint32_t kind = get_arg_val<uint32_t>(0);
    const uint32_t cb_cache = kind ? CB_CACHE_V : CB_CACHE_K;
    const uint32_t cb_out = kind ? CB_OUT_V : CB_OUT_K;
    compute_kernel_hw_startup(cb_cache, cb_out);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    cb_wait_front(CB_INFO, 1);
    const uint32_t tiles = read_tile_value(CB_INFO, 0, 0);
    cb_pop_front(CB_INFO, 1);
    for (uint32_t t = 0; t < tiles; ++t) {
        cb_wait_front(cb_cache, 1);
        cb_wait_front(CB_STAGE, 1);
        cb_wait_front(CB_MASK, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_cache);
        copy_init(cb_cache);
        copy_tile(cb_cache, 0, 0);
        reconfig_data_format_srca(CB_STAGE);
        copy_init(CB_STAGE);
        copy_tile(CB_STAGE, 0, 1);
        copy_tile(CB_MASK, 0, 2);
        SFPU(merge_rows);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        cb_reserve_back(cb_out, 1);
        pack_tile(0, cb_out);
        cb_push_back(cb_out, 1);
        tile_regs_release();
        cb_pop_front(cb_cache, 1);
        cb_pop_front(CB_STAGE, 1);
        cb_pop_front(CB_MASK, 1);
    }
}
