// SPDX-License-Identifier: MIT
//
// attn_row writer: this worker's partials (rows 0..3 of four output tiles and of a statistics tile, one partial per
// chunk, split.hpp) into their slots of worker (g, 0)'s receive buffer, then (worker (g, 0)) the gated rows of
// heads 3g .. 3g+2 into row `row` of the output tiles. See attn_row.py.
//
//   CB_WINFO  from the reader, once: word 0 this worker's partials (chunks), 1 the slot of its first partial,
//             2 the partials of head g in all
//
// Compile-time args: 0 MAX_PARTIALS (the receive buffer's partial slots), then TensorAccessorArgs of the output
// Runtime args:      0 s, 1 and 2 NoC x and y of worker (g, 0), 3 output address, 4 g, 5 byte offset of the
//                    request's row in a bfloat16 tile (faces 0 and 1, or 2 and 3)

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t CB_O = 10, CB_ML = 11, CB_RECV = 12, CB_OUT = 15, CB_WINFO = 18;
constexpr uint32_t MAX_PARTIALS = get_compile_time_arg_val(0);
constexpr auto out_args = TensorAccessorArgs<1>();
constexpr uint32_t F32_TILE = 4096, BF16_TILE = 2048, HD_TILES = 4, G = 3, PARTIAL_TILES = HD_TILES + 1;
#ifdef ATTN_TWO_ROWS
constexpr uint32_t PARTIAL_BYTES = 8 * 16 * 4;   // 2 groups of three query heads
#else
constexpr uint32_t PARTIAL_BYTES = 4 * 16 * 4;
#endif
constexpr uint32_t F32_FACE = 1024, BF16_FACE = 512, BF16_ROW = 32;

typedef uint32_t __attribute__((may_alias)) word_t;
#ifdef ATTN_DUPLEX
constexpr uint32_t CB_V = 3, BLOCK = 64, KV = 8, MAX_TILES = 7;
constexpr auto v_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
#ifdef ATTN_CACHE_BFP8
constexpr uint32_t CACHE_TILE = 1088;
#else
constexpr uint32_t CACHE_TILE = 2048;
#endif
inline uint32_t key_tile(const volatile tt_l1_ptr word_t* pages, uint32_t g, uint32_t j) {
    return ((pages[j / 2] * KV + g) * 2 + j % 2) * HD_TILES;
}
#ifdef SHARE_KV
constexpr uint32_t PEERS = SHARE_KV - 1;
#include "peer.hpp"
#endif

struct ValueRows {
    const volatile tt_l1_ptr word_t* pages;
    uint32_t first, count;
    bool share;
    void send(uint32_t g, uint32_t c) const {
        const auto cache = TensorAccessor(v_args, get_arg_val<uint32_t>(6), CACHE_TILE);
        const uint32_t at = first + c * MAX_TILES;
        const uint32_t remain = count - c * MAX_TILES;
        const uint32_t n = remain < MAX_TILES ? remain : MAX_TILES;
#ifdef ATTN_TWO_ROWS
        constexpr uint32_t reserved = MAX_TILES;
#else
        const uint32_t reserved = n;
#endif
        cb_reserve_back(CB_V, HD_TILES * reserved);
        const uint32_t dst = get_write_ptr(CB_V);
#ifdef SHARE_KV
        shared_read(cache, pages, g, at, n, dst, share, 2 + 2 * (c & 1));
#else
        for (uint32_t t = 0; t < n; ++t) {
            const uint32_t tile = key_tile(pages, g, at + t);
            for (uint32_t i = 0; i < HD_TILES; ++i) {
                noc_async_read(cache.get_noc_addr(tile + i), dst + (t * HD_TILES + i) * CACHE_TILE, CACHE_TILE);
            }
        }
        noc_async_read_barrier();
#endif
        cb_push_back(CB_V, HD_TILES * reserved);
    }
};
#endif
}  // namespace

void kernel_main() {
    const uint32_t s = get_arg_val<uint32_t>(0);
    const uint32_t lead_x = get_arg_val<uint32_t>(1), lead_y = get_arg_val<uint32_t>(2);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(3), BF16_TILE);
    const uint32_t g = get_arg_val<uint32_t>(4), row = get_arg_val<uint32_t>(5);
#ifdef ATTN_TWO_ROWS
    const auto out2 = TensorAccessor(out_args,get_arg_val<uint32_t>(7), BF16_TILE);
    const uint32_t row2 = get_arg_val<uint32_t>(8);
#endif
#ifdef ATTN_TWO_ROWS
    const uint32_t base = get_write_ptr(CB_RECV);
    uint32_t passes = 1;
    for (uint32_t phase = 0; phase < passes; ++phase) {
    const uint32_t semaphore = get_semaphore(phase);
#else
    const uint32_t semaphore = get_semaphore(0);
#endif
    auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(semaphore);

#ifdef ATTN_DUPLEX
    ValueRows values{};
#endif
    cb_wait_front(CB_WINFO, 1);
    uint32_t chunks, first_slot, partials;
    {
        const volatile tt_l1_ptr word_t* info = reinterpret_cast<const volatile tt_l1_ptr word_t*>(get_read_ptr(CB_WINFO));
        chunks = info[0];
        first_slot = info[1];
        partials = info[2];
#ifdef ATTN_TWO_ROWS
        passes = info[7];
#endif
#ifdef ATTN_DUPLEX
        values.pages = reinterpret_cast<const volatile tt_l1_ptr word_t*>(info[3]);
        values.first = info[4];
        values.count = info[5];
#ifdef ATTN_WINDOW_RETAIN
        if (info[8]) values.count = 0;  // CB_V still holds the first pass
#endif
#ifdef SHARE_KV
        values.share = info[6];
#endif
#endif
    }
    cb_pop_front(CB_WINFO, 1);
#ifdef ATTN_KEEP_PANELS
    if (chunks == 0) {
#ifdef ATTN_TWO_ROWS
        // At a panel boundary the second query can activate another worker.
        // Drain its next descriptor even when this phase has no partial.
        continue;
#else
        return;
#endif
    }
#endif
    if (s == 0) {
        cb_reserve_back(CB_RECV, PARTIAL_TILES * MAX_PARTIALS);
    }
    // The receive buffer has the same address on every worker of the program.
#if defined(ATTN_TWO_ROWS) && !defined(ATTN_WINDOW_RETAIN)
    // The second panel can arrive before the first reduction has consumed
    // all its partials. Its address and arrival counter are independent.
    const uint32_t slots = base + phase * PARTIAL_TILES * MAX_PARTIALS * F32_TILE;
#else
    const uint32_t slots = get_write_ptr(CB_RECV);
#endif
    const uint64_t lead_semaphore = get_noc_addr(lead_x, lead_y, semaphore);

#ifdef ATTN_DUPLEX
    // CB_V is double buffered for multi-chunk work. Prefetch the following
    // value panel while compute multiplies the keys of the current one.
    // Empty splits still send a neutral partial, without any V tiles.
    if (values.count) values.send(g, 0);
#endif
    for (uint32_t k = 0; k < chunks; ++k) {
#ifdef ATTN_DUPLEX
#ifdef ATTN_WINDOW_RETAIN
        if (values.count && k + 1 < chunks) values.send(g, k + 1);
#else
        if (k + 1 < chunks) values.send(g, k + 1);
#endif
#endif
        const uint32_t slot = slots + (first_slot + k) * PARTIAL_TILES * F32_TILE;
        cb_wait_front(CB_O, HD_TILES);
        cb_wait_front(CB_ML, 1);
        const uint32_t o = get_read_ptr(CB_O);
        for (uint32_t i = 0; i < HD_TILES; ++i) {
            noc_async_write(o + i * F32_TILE, get_noc_addr(lead_x, lead_y, slot + i * F32_TILE), PARTIAL_BYTES);
            noc_async_write(o + i * F32_TILE + F32_FACE, get_noc_addr(lead_x, lead_y, slot + i * F32_TILE + F32_FACE),
                            PARTIAL_BYTES);
        }
        noc_async_write(get_read_ptr(CB_ML), get_noc_addr(lead_x, lead_y, slot + HD_TILES * F32_TILE), PARTIAL_BYTES);
        noc_async_write_barrier();
        cb_pop_front(CB_O, HD_TILES);
        cb_pop_front(CB_ML, 1);
    }
    noc_semaphore_inc(lead_semaphore, chunks);
    noc_async_atomic_barrier();
    if (s != 0) {
#ifdef ATTN_TWO_ROWS
        continue;
#else
        return;
#endif
    }

    noc_semaphore_wait(arrived, partials);
    noc_semaphore_set(arrived, 0);
#ifdef ATTN_TWO_ROWS
    cb_push_back(CB_RECV, PARTIAL_TILES * MAX_PARTIALS);
#else
    cb_push_back(CB_RECV, PARTIAL_TILES * partials);
#endif

    // Row r of the combined tile i is head 3g+r, columns 32i .. 32i+31: the request's row of output tile 4(3g+r)+i.
    for (uint32_t i = 0; i < HD_TILES; ++i) {
        cb_wait_front(CB_OUT, 1);
        const uint32_t tile = get_read_ptr(CB_OUT);
        for (uint32_t r = 0; r < G; ++r) {
            const uint32_t target = HD_TILES * (G * g + r) + i;
#ifdef ATTN_TWO_ROWS
#ifdef ATTN_FULL_PAIR
            const bool write_next = get_arg_val<uint32_t>(6) != 0;
#else
            constexpr bool write_next = true;
#endif
            if (write_next && phase + 1 == passes) {
                const uint32_t at = tile + (r + 4) * BF16_ROW;
                noc_async_write(at, out2.get_noc_addr(target, row2), BF16_ROW);
                noc_async_write(at + BF16_FACE, out2.get_noc_addr(target, row2 + BF16_FACE), BF16_ROW);
            }
            if (phase != 0) continue;
#endif
            noc_async_write(tile + r * BF16_ROW, out.get_noc_addr(target, row), BF16_ROW);
            noc_async_write(tile + BF16_FACE + r * BF16_ROW, out.get_noc_addr(target, row + BF16_FACE), BF16_ROW);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_OUT, 1);
    }
#ifdef ATTN_TWO_ROWS
    }
#endif
}
