// SPDX-License-Identifier: Apache-2.0
//
// relbias reader: prepares the two operands of the matmul that produces the attention mask of one decode step
// (the learned relative bias on the visible keys, a large negative value on the hidden ones). See window.h for the
// construction and relbias.py for the arithmetic.
//
//   R      [1,1,H,16]            the clipped relative heads of this token (one tile)
//   pos    int32 [1,1] row-major the position of this token, read on the device: the trace replays this program
//                                with a new position every step
//   table  [1,1,16,E]            the relative table with reversed columns, T[k, c] = P[k, E-1-c]
//
// R, the table and the two operand tiles are bfloat16, or float32 with the define RELBIAS_F32.
//
// Each core serves a contiguous range of 32-slot output tiles. Per tile it loads at most two half tiles of the
// table (none for a tile that lies outside the window) and builds the B tile in L1.
//
// Design references and upstream attribution are recorded in ../SOURCE_NOTES.md.
//
// Compile-time args: 0 cb_a, 1 cb_b, 2 cb_scratch, 3 H, 4 E, 5 output tiles, 6 cores, 7 grid_x,
//                    8 mode (0 sliding, 1 full), 9 bits of the hidden-slot value before the scale (in the element type),
//                    then TensorAccessorArgs: R, pos, table
// Common runtime args: 0 R address, 1 pos address, 2 table address

#include "assignment.h"
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "window.h"

namespace {
constexpr uint32_t CB_A = get_compile_time_arg_val(0);
constexpr uint32_t CB_B = get_compile_time_arg_val(1);
constexpr uint32_t CB_SCRATCH = get_compile_time_arg_val(2);
constexpr uint32_t HEADS = get_compile_time_arg_val(3);
constexpr uint32_t EXTENT = get_compile_time_arg_val(4);
constexpr uint32_t N_TILES = get_compile_time_arg_val(5);
constexpr uint32_t N_CORES = get_compile_time_arg_val(6);
constexpr uint32_t GRID_X = get_compile_time_arg_val(7);
constexpr uint32_t MODE = get_compile_time_arg_val(8);
constexpr uint32_t MASK_BITS = get_compile_time_arg_val(9);
constexpr auto r_args = TensorAccessorArgs<10>();
constexpr auto pos_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
constexpr auto table_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();

#ifdef RELBIAS_F32
using elem_t = uint32_t;
constexpr elem_t ONE = 0x3f800000u;                              // 1.0
#else
using elem_t = uint16_t;
constexpr elem_t ONE = 0x3f80;
static_assert(MASK_BITS <= 0xffff, "relbias: the hidden-slot value must be bfloat16 bits");
#endif
constexpr uint32_t TILE_BYTES = 32 * 32 * sizeof(elem_t);
constexpr uint32_t HALF_BYTES = relbias::HALF_TILE * sizeof(elem_t);   // faces 0 and 1 of a tile
constexpr uint32_t HALVES_AT = 64;                               // scratch: the position word, then the two halves
static_assert(HALVES_AT + 2 * HALF_BYTES <= 2 * TILE_BYTES, "relbias: the scratch buffer is two tiles");
static_assert(HEADS >= 1 && HEADS <= 32 && EXTENT % 32 == 0 && EXTENT >= 32, "relbias: unsupported heads or extent");
static_assert(N_CORES >= 1 && N_CORES <= N_TILES && MODE <= 1, "relbias: bad arguments");
}  // namespace

void kernel_main() {
    const auto job = relbias::assignment(get_absolute_logical_y() * GRID_X + get_absolute_logical_x(), N_CORES);
    const uint32_t task = job.local;
    const uint32_t first = N_TILES * task / N_CORES;
    const uint32_t end = N_TILES * (task + 1) / N_CORES;
    const auto r = TensorAccessor(r_args, get_common_arg_val<uint32_t>(3 * job.request + 0), TILE_BYTES);
    const auto position = TensorAccessor(pos_args, get_common_arg_val<uint32_t>(3 * job.request + 1));
    const auto table = TensorAccessor(table_args, get_common_arg_val<uint32_t>(3 * job.request + 2), TILE_BYTES);

    // Scratch memory: the two pages of a buffer that only this kernel uses (nothing consumes it).
    cb_reserve_back(CB_SCRATCH, 2);
    const uint32_t scratch = get_write_ptr(CB_SCRATCH);
    const uint32_t halves = scratch + HALVES_AT;

    // ---- A: R with the 1.0 column, once ----
    cb_reserve_back(CB_A, 1);
    const uint32_t a = get_write_ptr(CB_A);
    noc_async_read(r.get_noc_addr(0), a, TILE_BYTES);
    noc_async_read(position.get_noc_addr(0), scratch, 4);
    noc_async_read_barrier();
    const int32_t absolute_pos = static_cast<int32_t>(*reinterpret_cast<volatile uint32_t*>(scratch));
#ifdef RELBIAS_LOCAL_POSITION
    const int32_t pos = EXTENT + (absolute_pos & 31);
#else
    const int32_t pos = absolute_pos;
#endif
    relbias::patch_a(reinterpret_cast<volatile elem_t*>(a), HEADS, ONE);
    cb_push_back(CB_A, 1);

    // ---- B: one tile per output tile ----
    for (uint32_t tile = first; tile < end; ++tile) {
        const relbias::Plan p = relbias::plan(pos, tile, EXTENT);
        cb_reserve_back(CB_B, 1);
        const uint32_t b = get_write_ptr(CB_B);
        if (p.tile[0] >= 0) {
            noc_async_read(table.get_noc_addr(static_cast<uint32_t>(p.tile[0]), 0), halves, HALF_BYTES);
        }
        if (p.tile[1] >= 0) {
            noc_async_read(table.get_noc_addr(static_cast<uint32_t>(p.tile[1]), 0), halves + HALF_BYTES, HALF_BYTES);
        }
        noc_async_read_barrier();
        relbias::build_b(reinterpret_cast<const volatile elem_t*>(halves), p, reinterpret_cast<volatile elem_t*>(b), MODE,
                         static_cast<elem_t>(MASK_BITS), EXTENT);
        cb_push_back(CB_B, 1);
    }
}
