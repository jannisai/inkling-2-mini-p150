// SPDX-License-Identifier: MIT
//
// rowproj writer. Every core sends row 0 of its partial tile (face 0 at byte 0, face 1 at byte 1024; 64 bytes each)
// into page s of its group's leader's receive buffer and increments the leader's semaphore. The leader (s = 0) then
// makes the receive buffer available, waits for all S deliveries (its own included), resets the semaphore (so a
// replayed trace finds it clear), and finally writes row 0 of the summed tile into the output tensor's tile n.
//
// Row 0 of a float32 tile: face 0 row 0 = 16 values at byte 0, face 1 row 0 = 16 values at byte 1024.
//
// Compile-time args: 0 cb_part, 1 cb_recv, 2 S, 3 grid_x, then TensorAccessorArgs(out)
// Common runtime args: 0 output address, then the PHYSICAL noc (x, y) of every group's leader: 1 + 2 n, 2 + 2 n
// Defines ROWPROJ_TILES=T and ROWPROJ_N_TILES (S must be 1): this core writes row 0 of each of its T result tiles
//                    straight into the output, as they arrive. No partials are sent and no semaphore is used.
// Define ROWPROJ_SLOT_SUM: the two pieces of stripe s go to the first two face rows of block s of the leader's
//                    receive buffer (256 bytes per block, 16 blocks to a tile), and the leader's sum comes back
//                    in block 0 of its tile: pieces at bytes 0 and 64. See compute.cpp.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t CB_PART = get_compile_time_arg_val(0);
constexpr uint32_t CB_RECV = get_compile_time_arg_val(1);
constexpr uint32_t S = get_compile_time_arg_val(2);
constexpr uint32_t GRID_X = get_compile_time_arg_val(3);
constexpr uint32_t F32_TILE = 32 * 32 * 4;
constexpr uint32_t FACE = 16 * 16 * 4;
#ifdef ROWPROJ_SLOT_SUM
constexpr uint32_t SLOT = 4 * 64;                  // a stripe's place at the leader: four face rows
constexpr uint32_t SECOND = 64;                    // its face-1 piece: the block's second face row
constexpr uint32_t RECV_TILES = (S * ROWPROJ_SUM_GROUPS + 15) / 16;
#else
constexpr uint32_t SLOT = F32_TILE;                // a whole tile per stripe, the pieces where a tile has them
constexpr uint32_t SECOND = FACE;
constexpr uint32_t RECV_TILES = S;
#endif
constexpr auto out_args = TensorAccessorArgs<4>();
#ifdef ROWPROJ_REQUEST_ROWS
static_assert(ROWPROJ_REQUEST_ROWS >= 2 && ROWPROJ_REQUEST_ROWS <= 16);
#ifdef ROWPROJ_SLOT_SUM
// Stripe s of pair p is stored at block p*S+s. Each of the two rows
// occupies 128 bytes. The math worker reduces those rows in parallel.
static_assert((ROWPROJ_REQUEST_ROWS + 1)/2 == ROWPROJ_SUM_GROUPS);
#endif
constexpr uint32_t face_row_offset(uint32_t request, uint32_t value_bytes) {
    // Alternate the top and bottom pair of faces. Two BF16 rows per input
    // transfer keep every source and destination aligned to 64 bytes.
    return (request % 2) * (2 * 256 * value_bytes) + (request / 2) * (2 * 16 * value_bytes);
}
#endif
}  // namespace

void kernel_main() {
    const uint32_t task = get_absolute_logical_y() * GRID_X + get_absolute_logical_x();
    const uint32_t n = task / S;
    const uint32_t s = task % S;
#ifdef ROWPROJ_TILES
    {
        const auto wide_out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), F32_TILE);
        for (uint32_t t = 0; t < ROWPROJ_TILES; ++t) {
            const uint32_t nt = n * ROWPROJ_TILES + t;                  // output tile (S == 1: n == task)
            if (nt >= ROWPROJ_N_TILES) {
                break;
            }
            cb_wait_front(CB_PART, 1);
            const uint32_t row = get_read_ptr(CB_PART);
            noc_async_write(row, wide_out.get_noc_addr(nt, 0), 64);
            noc_async_write(row + FACE, wide_out.get_noc_addr(nt, FACE), 64);
            noc_async_write_barrier();                                  // the page is reused by the next tile
            cb_pop_front(CB_PART, 1);
        }
        (void)s;
        return;
    }
#endif
#ifdef ROWPROJ_SPLIT_READ
    // This DM processor is idle until the first partial is ready. Load the BF16
    // activation on its NoC while the other processor streams the weight tiles.
    constexpr uint32_t arg = out_args.next_compile_time_args_offset();
    constexpr uint32_t cb_x = get_compile_time_arg_val(arg);
    constexpr uint32_t kt = get_compile_time_arg_val(arg + 1);
    constexpr auto x_args = TensorAccessorArgs<arg + 2>();
#if defined(ROWPROJ_FP32) && !defined(ROWPROJ_X_BF16)
    constexpr uint32_t input_bytes = 4;
#else
    constexpr uint32_t input_bytes = 2;                      // a bf16 row (ROWPROJ_X_BF16: against float32 weights)
#endif
    constexpr uint32_t tile_bytes = 1024 * input_bytes;
    constexpr uint32_t face_bytes = 256 * input_bytes;
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(1), tile_bytes);

    cb_reserve_back(cb_x, kt);
    const uint32_t dst = get_write_ptr(cb_x);
    for (uint32_t i = 0; i < kt; ++i) {
        const uint32_t page = s * kt + i;
#ifdef ROWPROJ_ROUTER_TILE
        // The gate/up panel already contains every live request on its own tile row.
        static_assert(input_bytes == 2);
        noc_async_read(x.get_noc_addr(page), dst + i * tile_bytes, tile_bytes);
#elif defined(ROWPROJ_PACKED_SPANS)
        constexpr uint32_t active = (ROWPROJ_REQUEST_ROWS/2)*64;
        for (uint32_t pair = 0; pair < 2; ++pair) {
            const uint32_t offset = 2*face_bytes*pair;
            const uint32_t local = dst + i*tile_bytes + offset;
#if ROWPROJ_PACKED_SPANS == 4
            noc_async_read(x.get_noc_addr(page, offset), local, active);
            noc_async_read(x.get_noc_addr(page, offset+face_bytes), local+face_bytes, active);
#else
            noc_async_read(x.get_noc_addr(page, offset), local, face_bytes+active);
#endif
        }
#else
        noc_async_read(x.get_noc_addr(page, 0), dst + i * tile_bytes, 64);
        noc_async_read(x.get_noc_addr(page, face_bytes), dst + i * tile_bytes + face_bytes, 64);
#ifdef ROWPROJ_REQUEST_ROWS
        for (uint32_t r = 1; r < ROWPROJ_REQUEST_ROWS; ++r) {
            const auto other = TensorAccessor(x_args, get_common_arg_val<uint32_t>(2 * r), tile_bytes);
            const uint32_t row = dst + i * tile_bytes + face_row_offset(r, input_bytes);
            noc_async_read(other.get_noc_addr(page, 0), row, 64);
            noc_async_read(other.get_noc_addr(page, face_bytes), row + face_bytes, 64);
        }
#endif
#endif
    }
    noc_async_read_barrier();
    cb_push_back(cb_x, kt);
#ifdef ROWPROJ_REQUEST_ROWS
    constexpr uint32_t first_leader_arg = 2 * ROWPROJ_REQUEST_ROWS;
#else
    constexpr uint32_t first_leader_arg = 2;
#endif
#else
    constexpr uint32_t first_leader_arg = 1;
#endif
    const uint32_t lx = get_common_arg_val<uint32_t>(first_leader_arg + 2 * n);        // physical noc coordinates of the leader
    const uint32_t ly = get_common_arg_val<uint32_t>(first_leader_arg + 2 * n + 1);
    const uint64_t recv = get_noc_addr(lx, ly, get_write_ptr(CB_RECV) + s * SLOT);
    const uint64_t sem = get_noc_addr(lx, ly, get_semaphore(0));

    cb_wait_front(CB_PART, 1);
    const uint32_t partial = get_read_ptr(CB_PART);
#ifdef ROWPROJ_PANEL_ROWS
    // A stripe contributes 32 FP32 values per live row. Panel rows
    // 0..7 use offsets 0, 128, ... within each of the two upper faces.
    static_assert(ROWPROJ_PANEL_ROWS <= 8 && (ROWPROJ_PANEL_ROWS + 1) / 2 == ROWPROJ_SUM_GROUPS);
    for (uint32_t r = 0; r < ROWPROJ_PANEL_ROWS; ++r) {
        const uint32_t dest = (r / 2) * S * SLOT + (r % 2) * 128;
        noc_async_write(partial + r * 128, recv + dest, 64);
        noc_async_write(partial + r * 128 + FACE, recv + dest + SECOND, 64);
    }
#elif defined(ROWPROJ_WHOLE_PARTIAL) || defined(ROWPROJ_ROUTER_TILE)
    // Each stripe already owns a complete receive tile. Transfer it as
    // one contiguous block, leaving the live row offsets unchanged.
    static_assert(SLOT == F32_TILE);
    noc_async_write(partial, recv, F32_TILE);
#else
    noc_async_write(partial, recv, 64);
    noc_async_write(partial + FACE, recv + SECOND, 64);
#ifdef ROWPROJ_REQUEST_ROWS
    for (uint32_t r = 1; r < ROWPROJ_REQUEST_ROWS; ++r) {
        const uint32_t offset = face_row_offset(r, 4);
#ifdef ROWPROJ_SLOT_SUM
        const uint32_t dest = (r/2)*S*SLOT + (r%2)*128;
#else
        const uint32_t dest = offset;
#endif
        noc_async_write(partial + offset, recv + dest, 64);
        noc_async_write(partial + offset + FACE, recv + dest + SECOND, 64);
    }
#endif
#endif
    noc_async_write_barrier();
    noc_semaphore_inc(sem, 1);
    noc_async_atomic_barrier();
    cb_pop_front(CB_PART, 1);
    if (s != 0) {
        return;
    }

    cb_reserve_back(CB_RECV, RECV_TILES);
    auto own_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(own_sem, S);
    noc_semaphore_set(own_sem, 0);
    cb_push_back(CB_RECV, RECV_TILES);

    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), F32_TILE);
    cb_wait_front(CB_PART, 1);                                // the summed tile from the leader's compute
    const uint32_t result = get_read_ptr(CB_PART);
#ifdef ROWPROJ_PANEL_ROWS
    // Each pair occupies one 256-byte block after the SFPU reduction.
    const uint64_t tile = out.get_noc_addr(n);
    for (uint32_t r = 0; r < ROWPROJ_PANEL_ROWS; ++r) {
        noc_async_write(result + r * 128, tile + r * 128, 64);
        noc_async_write(result + r * 128 + SECOND, tile + r * 128 + FACE, 64);
    }
#elif defined(ROWPROJ_ROUTER_TILE)
    noc_async_write(result, out.get_noc_addr(n), F32_TILE);
#else
    noc_async_write(result, out.get_noc_addr(n, 0), 64);
    noc_async_write(result + SECOND, out.get_noc_addr(n, FACE), 64);
#ifdef ROWPROJ_REQUEST_ROWS
    for (uint32_t r = 1; r < ROWPROJ_REQUEST_ROWS; ++r) {
        const auto other = TensorAccessor(out_args, get_common_arg_val<uint32_t>(2 * r + 1), F32_TILE);
#ifdef ROWPROJ_SLOT_SUM
        const uint32_t offset = r * 128;
#else
        const uint32_t offset = face_row_offset(r, 4);
#endif
        noc_async_write(result + offset, other.get_noc_addr(n, 0), 64);
        noc_async_write(result + offset + SECOND, other.get_noc_addr(n, FACE), 64);
    }
#endif
#endif
    noc_async_write_barrier();
    cb_pop_front(CB_PART, 1);
}
