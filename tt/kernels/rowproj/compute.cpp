// SPDX-License-Identifier: Apache-2.0
//
// rowproj compute, in two phases with separate Dest sections (the sequencing of the reference message-down program,
// which runs on this build): every core first forms the partial dot products of its K-slice for one 32-wide N-tile
// and packs them; the group's leader (s = 0) then re-acquires Dest, loads the S partial rows that the stripes
// delivered into its receive buffer (its own included) and adds them.
//
//   phase 1, core (n, s):  Dest[0] = sum over the slice's K tiles of  x[k-tile] * W[k-tile, n-tile]
//                         (FPU, bf16 products, float32 accumulate: the same arithmetic as ttnn.matmul on this card)
//   phase 2, leader:       Dest[0] = partial_0;  for s = 1..S-1:  Dest[1] = partial_s;  Dest[0] += Dest[1]
//                         (each partial unpacked straight into Dest and added on the SFPU: exact float32)
//
// Compile-time args: 0 cb_x, 1 cb_w, 2 cb_part, 3 cb_recv, 4 kt (K tiles per stripe), 5 n_tiles, 6 S, 7 grid_x
// Define ROWPROJ_TILES=T (S must be 1): this core computes T output tiles one after the other from the same x;
//                    there is no second phase (one stripe: nothing to add). See reader.cpp.
// Define ROWPROJ_SLOT_SUM: the leader's second phase without one unpack and one whole-tile addition per stripe.
//                    Only row 0 of a partial tile carries values, and the writer delivers that row as two pieces
//                    of 16 into the first two face rows of block s of the receive buffer (a block is four face
//                    rows, 256 bytes; 16 blocks to a tile). The leader unpacks ceil(S / 16) tiles and adds the
//                    blocks with two SFPU loads each, in the same order: the sums are the same bits. The result
//                    lies in block 0: its two pieces are bytes 0..63 and 64..127 of the packed tile.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

#if defined(ROWPROJ_SLOT_SUM) && defined(TRISC_MATH)
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace {
// Block s of Dest is SFPU loads 2 s and 2 s + 1: the even and the odd columns of its four face rows.
template <int STRIPES, int PAIR = 0>
inline void add_blocks() {
    constexpr int first = 2 * PAIR * STRIPES;
    sfpi::vFloat even = sfpi::dst_reg[first], odd = sfpi::dst_reg[first + 1];
#pragma GCC unroll 64
    for (int s = 1; s < STRIPES; ++s) {
        even = even + sfpi::vFloat(sfpi::dst_reg[first + 2 * s]);
        odd = odd + sfpi::vFloat(sfpi::dst_reg[first + 2 * s + 1]);
    }
    sfpi::dst_reg[2 * PAIR] = even;
    sfpi::dst_reg[2 * PAIR + 1] = odd;
    if constexpr (PAIR + 1 < ROWPROJ_SUM_GROUPS)
        add_blocks<STRIPES, PAIR + 1>();
}
}  // namespace
#endif

namespace {
constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_W = get_compile_time_arg_val(1);
constexpr uint32_t CB_PART = get_compile_time_arg_val(2);
constexpr uint32_t CB_RECV = get_compile_time_arg_val(3);
constexpr uint32_t KT = get_compile_time_arg_val(4);
constexpr uint32_t N_TILES = get_compile_time_arg_val(5);
constexpr uint32_t S = get_compile_time_arg_val(6);
constexpr uint32_t GRID_X = get_compile_time_arg_val(7);

// A float32 tile from a circular buffer straight into Dest tile `dest` (exact).
void load(uint32_t cb, uint32_t src, uint32_t dest) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, src, dest);
}

// Dest tile 0 of the current section into the one-page cb (the caller has reserved it), then release and push.
void pack_out(uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    pack_tile(0, cb);
    tile_regs_release();
    cb_push_back(cb, 1);
}
}  // namespace

void kernel_main() {
    const uint32_t task = get_absolute_logical_y() * GRID_X + get_absolute_logical_x();
    const uint32_t stripe = task % S;

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_W, CB_PART);
#ifdef ROWPROJ_TILES
    static_assert(S == 1, "rowproj: several output tiles per core need one stripe per tile");
    cb_wait_front(CB_X, KT);
    reconfig_data_format<SrcOrder::Reverse>(CB_X, CB_W);
    matmul_block_init(CB_X, CB_W, 0, 1, 1, 1);
    for (uint32_t t = 0; t < ROWPROJ_TILES; ++t) {
        if (task * ROWPROJ_TILES + t >= N_TILES) {
            break;
        }
        cb_wait_front(CB_W, KT);                            // the K tiles of output tile t (pushed as a unit)
        cb_reserve_back(CB_PART, 1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < KT; ++k) {                 // Dest[0] += x[k] * W[k, tile]
            matmul_block(CB_X, CB_W, k, k, 0, 0, 1, 1, 1);
        }
        pack_out(CB_PART);                                  // the writer stores this row in the output
        cb_pop_front(CB_W, KT);
    }
    cb_pop_front(CB_X, KT);
    (void)stripe;
    return;
#endif
    cb_wait_front(CB_X, KT);
    cb_wait_front(CB_W, KT);
    cb_reserve_back(CB_PART, 1);
    reconfig_data_format<SrcOrder::Reverse>(CB_X, CB_W);
    // One K tile per call: A is 1 x 1 (x tile k), B is 1 x 1 (W tile k), C is 1 x 1 in Dest. The init's block shape
    // must match the call's. (kt_dim > 1 per call compiles but gives wrong numbers on this build; and the kernel is
    // bound by each core's weight reads, not by the number of calls.)
    matmul_block_init(CB_X, CB_W, 0, 1, 1, 1);
    tile_regs_acquire();
    for (uint32_t k = 0; k < KT; ++k) {                     // Dest[0] += x[k] * W[k, n]
        matmul_block(CB_X, CB_W, k, k, 0, 0, 1, 1, 1);
    }
    pack_out(CB_PART);                                      // the writer sends this row to the leader (itself for s = 0)
    cb_pop_front(CB_X, KT);
    cb_pop_front(CB_W, KT);
    if (stripe != 0) {
        return;
    }

    // Leader: all S partial rows of tile n are in the receive buffer (the writer pushed them after the semaphore).
#ifdef ROWPROJ_SLOT_SUM
    constexpr uint32_t RECV_TILES = (S * ROWPROJ_SUM_GROUPS + 15) / 16;
    static_assert(RECV_TILES <= 8, "rowproj: the receive tiles must fit one float32 Dest");
    cb_wait_front(CB_RECV, RECV_TILES);
    cb_reserve_back(CB_PART, 1);                            // free again once the writer has sent our own partial
    tile_regs_acquire();
    for (uint32_t t = 0; t < RECV_TILES; ++t) {
        load(CB_RECV, t, t);
    }
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(add_blocks<S>, 0, VectorMode::RC_custom)));
    pack_out(CB_PART);
    cb_pop_front(CB_RECV, RECV_TILES);
#else
    cb_wait_front(CB_RECV, S);
    cb_reserve_back(CB_PART, 1);                            // free again once the writer has sent our own partial
    tile_regs_acquire();
    load(CB_RECV, 0, 0);
    for (uint32_t s = 1; s < S; ++s) {
        load(CB_RECV, s, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);                           // Dest[0] += Dest[1]
    }
    pack_out(CB_PART);
    cb_pop_front(CB_RECV, S);
#endif
}
