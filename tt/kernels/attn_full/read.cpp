// SPDX-License-Identifier: MIT
//
// attn_full reader: everything worker (g, s) of one row of a full-attention visit multiplies, in the order the
// compute kernel takes it. See attn_full.py. Original to this repository, derived from our attn_row reader: the
// keys run from position 0 (no window), the caches may hold block-float tiles, and the page table is read for this
// worker's keys only.
//
//   CB_INFO    words: local tiles, first slot, future mask, total partials, first key tile, position,
//              local partials (only for ATTN_FIXED_PARTS)
//   CB_WINFO   for the writer (attn_row/write.cpp): local partials, first slot, total partials
//   CB_Q, CB_R the query rows and the relative rows of heads 3g .. 3g+2 in rows 0..2 of tiles of their own; R gets
//              zeros in columns 16..31 of those rows. Once.
//   CB_E0      a column of ones, once, if the last key tile needs the future mask
//   per chunk of at most MAX_TILES key tiles (split.hpp):
//     CB_SH        with the first chunk only: the two shift tiles of the position (every chunk that is not far
//                  uses them)
//     CB_T         unless the chunk is far: the table tiles a .. a+n of the chunk's window (zero tiles outside the
//                  table)
//     CB_MASK      the future mask row of the last key tile (last chunk), as needed
//     CB_K         the four tiles of each key tile (32 keys, head g, a quarter of the head dimension)
//     CB_V         the same of the values, after everything above has arrived
//   (s == 0)   CB_SINK rows 0..2 = the sink of heads 3g..3g+2 (z units) in every column; CB_GATE tiles 0..3 rows
//              0..2 = the gate's pre-activation of those heads, columns 32i .. 32i+31
//
// Define ATTN_TABLE_SHIFTS=P (decode60 round 23): the table input is the reversed table's 32 column shifts, and
// each key tile's window goes straight into CB_WIN (rows 0..15) in place of CB_T and CB_SH, as attn_row/read.cpp
// describes; faces 2 and 3 of the P pages of CB_WIN are zeroed once.
//
// ATTN_TWO_ROWS packs a second query into rows 4..6. Both positions
// belong to one key tile in a single sequence. Read the cache once,
// put the two shifted position tables and masks into separate halves,
// and select the right half with R and E0 for each group of heads.
// Arguments 26..30 carry the second Q, relative row, position, sink and bundle.
//
// Compile-time args: 0 splits S, 1 relative extent E, 2 block (64), 3 page table entries, 4 MAX_TILES, 5 gate tile
//                    offset, 6 bytes of a K tile, 7 bytes of a V tile, then TensorAccessorArgs: q, rel, table,
//                    k cache, v cache, position, pages, constants, sink, bundle
// Runtime args:      0 g, 1 s, 2.. the ten addresses in the same order (of this worker's row)
// With ATTN_EXCHANGE_AT: 12 role (0 alone, 1 first, 2 second), 13..14 peer x/y, 15 peer position address
// With ATTN_READ_FAN: 12 zero-based lane, 13.. list of (x, y, position address) in lane order.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "../projection_row.hpp"
#include "split.hpp"

namespace {
constexpr uint32_t CB_Q = 0, CB_R = 1, CB_K = 2, CB_V = 3, CB_T = 4, CB_SH = 5, CB_MASK = 7, CB_E0 = 8;
constexpr uint32_t CB_SINK = 13, CB_GATE = 14, CB_INFO = 16, CB_SCRATCH = 17, CB_WINFO = 18;
#ifdef ATTN_TABLE_SHIFTS
constexpr uint32_t CB_WIN = 6, WIN_PAGES = ATTN_TABLE_SHIFTS;
#endif
constexpr uint32_t SPLITS = get_compile_time_arg_val(0);
constexpr uint32_t EXTENT = get_compile_time_arg_val(1);
constexpr uint32_t BLOCK = get_compile_time_arg_val(2);
constexpr uint32_t PAGES = get_compile_time_arg_val(3);
constexpr uint32_t MAX_TILES = get_compile_time_arg_val(4);
constexpr uint32_t GATE_OFFSET = get_compile_time_arg_val(5);
constexpr uint32_t K_BYTES = get_compile_time_arg_val(6);
constexpr uint32_t V_BYTES = get_compile_time_arg_val(7);
constexpr auto q_args = TensorAccessorArgs<8>();
constexpr auto r_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
constexpr auto t_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
constexpr auto k_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
constexpr auto pos_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
constexpr auto pages_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
constexpr auto c_args = TensorAccessorArgs<pages_args.next_compile_time_args_offset()>();
constexpr auto sink_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
constexpr auto b_args = TensorAccessorArgs<sink_args.next_compile_time_args_offset()>();

constexpr uint32_t KV = 8, G = 3, HD_TILES = 4;
constexpr uint32_t F32_TILE = 4096, BF16_TILE = 2048;
constexpr int32_t TABLE_TILES = EXTENT / 32;
constexpr uint32_t SH = 0, ABOVE = 96, E0 = 128, ZERO = 129;
// Scratch (64-byte aligned pieces): the position, the four q tiles, the rel tile, the sink tile, then this worker's
// entries of the page table (from a 64-byte boundary).
constexpr uint32_t AT_POS = 0, AT_Q = 64, AT_R = AT_Q + 4 * BF16_TILE, AT_SINK = AT_R + F32_TILE;
constexpr uint32_t AT_PAGES = AT_SINK + BF16_TILE;
static_assert(AT_PAGES % 64 == 0, "attn_full: the page entries start on a 64-byte boundary");

typedef uint32_t __attribute__((may_alias)) word_t;
inline volatile tt_l1_ptr word_t* words(uint32_t address) {
    return reinterpret_cast<volatile tt_l1_ptr word_t*>(address);
}
}  // namespace

void kernel_main() {
    const uint32_t g = get_arg_val<uint32_t>(0), s = get_arg_val<uint32_t>(1);
    const auto q = TensorAccessor(q_args, get_arg_val<uint32_t>(2), BF16_TILE);
    const auto rel = TensorAccessor(r_args, get_arg_val<uint32_t>(3), F32_TILE);
    const auto table = TensorAccessor(t_args, get_arg_val<uint32_t>(4), F32_TILE);
    const auto kc = TensorAccessor(k_args, get_arg_val<uint32_t>(5), K_BYTES);
    const auto vc = TensorAccessor(v_args, get_arg_val<uint32_t>(6), V_BYTES);
    const auto position = TensorAccessor(pos_args, get_arg_val<uint32_t>(7));
    const auto page_table = TensorAccessor(pages_args, get_arg_val<uint32_t>(8));
    const auto consts = TensorAccessor(c_args, get_arg_val<uint32_t>(9), F32_TILE);
    const auto sink = TensorAccessor(sink_args, get_arg_val<uint32_t>(10), BF16_TILE);
    constexpr uint32_t face_q = projection_face_bytes(b_args);
    const auto bundle = TensorAccessor(b_args, get_arg_val<uint32_t>(11));

    // The position, and meanwhile everything that does not depend on it.
    cb_reserve_back(CB_SCRATCH, 1);
    const uint32_t scratch = get_write_ptr(CB_SCRATCH);
    noc_async_read(position.get_noc_addr(0), scratch + AT_POS, 4);
#ifdef ATTN_TWO_ROWS
    const uint32_t other = scratch + AT_PAGES + ((PAGES * 4 + 63) & ~63u) + 256;
    const auto q2 = TensorAccessor(q_args, get_arg_val<uint32_t>(26), BF16_TILE);
    const auto rel2 = TensorAccessor(r_args, get_arg_val<uint32_t>(27), F32_TILE);
    const auto position2 = TensorAccessor(pos_args, get_arg_val<uint32_t>(28));
    const auto sink2 = TensorAccessor(sink_args, get_arg_val<uint32_t>(29), BF16_TILE);
    const auto bundle2 = TensorAccessor(b_args, get_arg_val<uint32_t>(30));
    noc_async_read(position2.get_noc_addr(0), other + AT_POS, 4);
    for (uint32_t i = 0; i < HD_TILES; ++i) {
        noc_async_read(q2.get_noc_addr(i), other + AT_Q + i * BF16_TILE, BF16_TILE);
    }
    noc_async_read(rel2.get_noc_addr(0), other + AT_R, F32_TILE);
    if (!s) noc_async_read(sink2.get_noc_addr(0), other + AT_SINK, BF16_TILE);
#endif
#ifdef ATTN_EXCHANGE_AT
    const uint32_t role = get_arg_val<uint32_t>(12);
    const uint32_t peer_at = AT_PAGES + ((PAGES * 4 + 63) & ~63u);
#ifdef ATTN_READ_FAN
    constexpr uint32_t fan = ATTN_READ_FAN;
    static_assert(fan == 3 || fan == 4);
    uint32_t px[fan], py[fan];
    for (uint32_t i = 0; i < fan; ++i) {
        px[i] = get_arg_val<uint32_t>(13 + i*3);
        py[i] = get_arg_val<uint32_t>(14 + i*3);
        if (i == role) continue;
        const auto other = TensorAccessor(pos_args, get_arg_val<uint32_t>(15 + i*3));
        noc_async_read(other.get_noc_addr(0), scratch + peer_at + i*64, 4);
    }
#else
    const uint32_t px = get_arg_val<uint32_t>(13), py = get_arg_val<uint32_t>(14);
    if (role) {
        const auto peer_pos = TensorAccessor(pos_args, get_arg_val<uint32_t>(15));
        noc_async_read(peer_pos.get_noc_addr(0), scratch + peer_at, 4);
    }
#endif
#endif
    for (uint32_t i = 0; i < HD_TILES; ++i) {
        noc_async_read(q.get_noc_addr(i), scratch + AT_Q + i * BF16_TILE, BF16_TILE);
    }
    noc_async_read(rel.get_noc_addr(0), scratch + AT_R, F32_TILE);
    if (s == 0) {
        noc_async_read(sink.get_noc_addr(0), scratch + AT_SINK, BF16_TILE);
    }
#ifdef ATTN_TABLE_SHIFTS
    // rows 16..31 (zero) of one tile of the shifted table into faces 2/3 of page 0 of CB_WIN
    const uint32_t win_base = get_write_ptr(CB_WIN);
    noc_async_read(table.get_noc_addr((g * SPLITS + s) % (32 * (TABLE_TILES + 1)), F32_TILE / 2),
                   win_base + F32_TILE / 2, F32_TILE / 2);
#endif
    noc_async_read_barrier();
    invalidate_l1_cache();
    const int32_t pos = static_cast<int32_t>(words(scratch + AT_POS)[0]);

#ifdef ATTN_TWO_ROWS
    const int32_t next = static_cast<int32_t>(words(other + AT_POS)[0]);
#endif

    // This worker's key tiles (split.hpp) and the page table entries they need.
    const uint32_t n_all = attn_full::tiles(pos);
#ifdef ATTN_EXCHANGE_AT
    // This is symmetric across peers on every replay, even when only the
    // second row crosses the context threshold or a tile/page boundary.
#ifdef ATTN_READ_FAN
    // At a tile boundary split into disjoint groups. All participants
    // see the same ordered membership for their tile on this replay.
    uint32_t live = 0, rank = 0;
    for (uint32_t i = 0; i < fan; ++i) {
        const int32_t other = i == role ? pos : static_cast<int32_t>(words(scratch + peer_at + i*64)[0]);
        if (other >= ATTN_EXCHANGE_AT && n_all == attn_full::tiles(other)) {
            if (i == role) rank = live;
            px[live] = px[i];
            py[live] = py[i];
            ++live;
        }
    }
    const bool exchange = pos >= ATTN_EXCHANGE_AT && live >= 2;
#else
    const int32_t peer_position = role ? static_cast<int32_t>(words(scratch + peer_at)[0]) : -1;
    const bool exchange = role && pos >= ATTN_EXCHANGE_AT && peer_position >= ATTN_EXCHANGE_AT &&
                          n_all == attn_full::tiles(peer_position);
#endif
    uint32_t phase = 0;
#endif
#ifdef ATTN_FIXED_PARTS
    constexpr uint32_t parts = ATTN_FIXED_PARTS;
    static_assert(parts >= SPLITS && parts <= 6);
    const auto slots = attn_full::share(parts, s, SPLITS);
    const auto mine = attn_full::coverage(n_all, slots, parts);
#else
    constexpr uint32_t parts = SPLITS;
    const attn_full::Share slots{s, 1};
    const auto mine = attn_full::share(n_all, s, SPLITS);
#endif
    const uint32_t last_tile = mine.first + mine.count;
    uint32_t page_base = 0;
    if (mine.count > 0) {
        const uint32_t lo_page = mine.first * 32 / BLOCK, hi_page = (last_tile - 1) * 32 / BLOCK;
        page_base = (lo_page * 4) & ~63u;
        const uint32_t page_end = ((hi_page + 1) * 4 + 63) & ~63u;
        noc_async_read(page_table.get_noc_addr(0, page_base), scratch + AT_PAGES, page_end - page_base);
        noc_async_read_barrier();
        invalidate_l1_cache();
    }
    // The physical page of logical page p, as read above.
    auto page_of = [&](uint32_t p) -> uint32_t { return words(scratch + AT_PAGES + p * 4 - page_base)[0]; };
    // The key tile j of head g in a cache [pages, KV, BLOCK, 128]: its first of four 32x32 tiles.
    auto key_tile = [&](uint32_t j) -> uint32_t {
        return ((page_of(j * 32 / BLOCK) * KV + g) * (BLOCK / 32) + (j * 32 % BLOCK) / 32) * HD_TILES;
    };

    const bool mask_last = mine.count > 0 && last_tile == n_all && (static_cast<uint32_t>(pos) & 31u) != 31u;
    cb_reserve_back(CB_INFO, 1);
    {
        volatile tt_l1_ptr word_t* info = words(get_write_ptr(CB_INFO));
        info[0] = mine.count;
        info[1] = slots.first;
        info[2] = mask_last ? 1u : 0u;
        info[3] = parts;
        info[4] = mine.first;
        info[5] = static_cast<uint32_t>(pos);
#ifdef ATTN_FIXED_PARTS
        info[6] = slots.count;
#endif
    }
    cb_push_back(CB_INFO, 1);
    cb_reserve_back(CB_WINFO, 1);
    {
        volatile tt_l1_ptr word_t* info = words(get_write_ptr(CB_WINFO));
        info[0] = slots.count;
        info[1] = slots.first;
        info[2] = parts;
#ifdef ATTN_TWO_ROWS
        info[7] = 1;
#endif
    }
    cb_push_back(CB_WINFO, 1);

    if (mine.count > 0) {
#ifdef ATTN_TABLE_SHIFTS
        // ---- once: faces 2/3 of the other pages of CB_WIN from page 0 (complete at the next read barrier)
        {
            const uint64_t zeros = get_noc_addr(win_base + F32_TILE / 2);
            for (uint32_t p = 1; p < WIN_PAGES; ++p) {
                noc_async_read(zeros, win_base + p * F32_TILE + F32_TILE / 2, F32_TILE / 2);
            }
        }
#endif
        // ---- once: Q and R rows of heads 3g .. 3g+2 into rows 0..2 of this worker's tiles, the ones column
        cb_reserve_back(CB_Q, HD_TILES);
        cb_reserve_back(CB_R, 1);
        const uint32_t qt = get_write_ptr(CB_Q), rt = get_write_ptr(CB_R);
        for (uint32_t r = 0; r < G; ++r) {
            const uint32_t h = G * g + r;
            const uint32_t src_row = (h / 16) * 2 * 256 + (h % 16) * 16;      // element index of (h, 0) in a tile
            for (uint32_t i = 0; i < HD_TILES; ++i) {
                // bf16: two faces of 16 values = 8 words each; face 1 is 256 values (128 words) further
                const volatile tt_l1_ptr word_t* from = words(scratch + AT_Q + i * BF16_TILE + src_row * 2);
                volatile tt_l1_ptr word_t* to = words(qt + i * BF16_TILE + r * 32);
                for (uint32_t x = 0; x < 8; ++x) {
                    to[x] = from[x];
                    to[128 + x] = from[128 + x];
                }
            }
            const volatile tt_l1_ptr word_t* from = words(scratch + AT_R + src_row * 4);
            volatile tt_l1_ptr word_t* to = words(rt + r * 64);
            for (uint32_t x = 0; x < 16; ++x) {
                to[x] = from[x];                                       // columns 0..15: R
                to[256 + x] = 0;                                       // columns 16..31 (face 1): zero
            }
        }
#ifdef ATTN_TWO_ROWS
        // Rows 4..6 carry the second set of heads. The upper half of R
        // selects the second relative table without coupling the queries.
        for (uint32_t r = 0; r < G; ++r) {
            const uint32_t h = G * g + r, src = h / 16 * 512 + h % 16 * 16;
            for (uint32_t i = 0; i < HD_TILES; ++i) {
                auto* from = words(other + AT_Q + i * BF16_TILE + src * 2);
                auto* to = words(qt + i * BF16_TILE + (4 + r) * 32);
                for (uint32_t x = 0; x < 8; ++x) {
                    to[x] = from[x];
                    to[128 + x] = from[128 + x];
                }
            }
            auto* from = words(other + AT_R + src * 4);
            auto* to = words(rt + (4 + r) * 64);
            for (uint32_t x = 0; x < 16; ++x) {
                to[x] = 0;
                to[256 + x] = from[x];
            }
        }
#endif
        cb_push_back(CB_Q, HD_TILES);
        cb_push_back(CB_R, 1);
        if (mask_last) {
            cb_reserve_back(CB_E0, 1);
            noc_async_read(consts.get_noc_addr(E0), get_write_ptr(CB_E0), F32_TILE);
            noc_async_read_barrier();
#ifdef ATTN_TWO_ROWS
            invalidate_l1_cache();
            for (uint32_t r = 4; r < 7; ++r) {
                auto* one = words(get_write_ptr(CB_E0) + r * 64);
                one[0] = 0;
                one[256] = 0x3f800000;
            }
#endif
            cb_push_back(CB_E0, 1);
        }

#ifndef ATTN_TABLE_SHIFTS
        // ---- once: the two shift tiles of the position (the same for every chunk that is not far; the last chunk
        // never is), handed over with the first chunk's operands
        {
            const uint32_t shift = static_cast<uint32_t>(static_cast<int32_t>(EXTENT) - 1 - pos) & 31u;
            cb_reserve_back(CB_SH, 2);
            noc_async_read(consts.get_noc_addr(SH + 2 * shift), get_write_ptr(CB_SH), F32_TILE);
            noc_async_read(consts.get_noc_addr(SH + 2 * shift + 1), get_write_ptr(CB_SH) + F32_TILE, F32_TILE);
        }
#else
        const uint32_t sigma = static_cast<uint32_t>(static_cast<int32_t>(EXTENT) - 1 - pos) & 31u;
#endif

        for (uint32_t k = 0; k < slots.count; ++k) {
#ifdef ATTN_FIXED_PARTS
            const auto part = attn_full::share(n_all, slots.first + k, parts);
#else
            const auto part = mine;
#endif
            const uint32_t end = part.first + part.count;
            // ---- per chunk: the window's table tiles (unless far), the mask row, the keys; then the values
            const uint32_t chunks = attn_full::chunks(part.count, MAX_TILES);
            for (uint32_t c = 0; c < chunks; ++c) {
                const uint32_t start = part.first + c * MAX_TILES;
                const uint32_t n = end - start < MAX_TILES ? end - start : MAX_TILES;
                const uint32_t reserved = attn_full::panel(n, MAX_TILES);
                const bool far = attn_full::far(pos, start, n, EXTENT);
                if (!far) {
                    // Column E-1-pos+32j+x of the reversed table is column shift + x of table tiles a(j), a(j)+1.
                    const int32_t a = attn_full::table_tile(pos, start, EXTENT);
#ifdef ATTN_TABLE_SHIFTS
                    // the window of key tile start+i: tile a+i+1 of shift sigma (zero outside -1 <= a+i < E/32)
                    cb_reserve_back(CB_WIN, reserved);
                    for (uint32_t i = 0; i < n; ++i) {
                        const int32_t u = a + static_cast<int32_t>(i) + 1;
                        const uint64_t src = (u >= 0 && u <= TABLE_TILES)
                                                 ? table.get_noc_addr(sigma * (TABLE_TILES + 1) + static_cast<uint32_t>(u))
                                                 : consts.get_noc_addr(ZERO);
                        noc_async_read(src, get_write_ptr(CB_WIN) + i * F32_TILE, F32_TILE / 2);
#ifdef ATTN_TWO_ROWS
                        const int32_t k = attn_full::table_tile(next, start, EXTENT) + static_cast<int32_t>(i) + 1;
                        const uint32_t shift2 = uint32_t(int32_t(EXTENT) - 1 - next) & 31u;
                        const uint64_t right = (k >= 0 && k <= TABLE_TILES)
                            ? table.get_noc_addr(shift2 * (TABLE_TILES + 1) + uint32_t(k))
                            : consts.get_noc_addr(ZERO);
                        noc_async_read(right, get_write_ptr(CB_WIN) + i * F32_TILE + F32_TILE / 2, F32_TILE / 2);
#endif
                    }
#else
                    cb_reserve_back(CB_T, reserved + 1);
                    for (uint32_t i = 0; i <= n; ++i) {
                        const int32_t x = a + static_cast<int32_t>(i);
                        const uint64_t src = (x >= 0 && x < TABLE_TILES) ? table.get_noc_addr(static_cast<uint32_t>(x))
                                                                         : consts.get_noc_addr(ZERO);
                        noc_async_read(src, get_write_ptr(CB_T) + i * F32_TILE, F32_TILE);
                    }
#endif
                }
                const bool here_last = mask_last && end == n_all && c + 1 == chunks;
                if (here_last) {
                    cb_reserve_back(CB_MASK, 1);
#ifdef ATTN_TWO_ROWS
                    noc_async_read(consts.get_noc_addr(ABOVE + (uint32_t(pos) & 31u)),
                                   get_write_ptr(CB_MASK), F32_TILE / 2);
                    noc_async_read(consts.get_noc_addr(ABOVE + (uint32_t(next) & 31u)),
                                   get_write_ptr(CB_MASK) + F32_TILE / 2, F32_TILE / 2);
#else
                    noc_async_read(consts.get_noc_addr(ABOVE + (static_cast<uint32_t>(pos) & 31u)), get_write_ptr(CB_MASK),
                                   F32_TILE);
#endif
                }
                cb_reserve_back(CB_K, HD_TILES * reserved);
#ifdef ATTN_EXCHANGE_AT
                if (exchange) {
                    // Both readers reserve the very same double-buffer offsets.
                    // Read complementary half-panels from DRAM, swapping sides
                    // between K and V to spread the accesses across the banks.
                    cb_reserve_back(CB_V, HD_TILES * reserved);
                    const uint32_t kt = get_write_ptr(CB_K), vt = get_write_ptr(CB_V);
#ifdef ATTN_READ_FAN
                    // One disjoint, contiguous segment per reader. Reverse
                    // the V assignment so a short final panel stays balanced.
                    const uint32_t tiles = HD_TILES*n;
                    const auto cut = [&](uint32_t i) {
                        return live == 3 ? (tiles*i)/3 : (tiles*i) >> (live == 4 ? 2 : 1);
                    };
                    const uint32_t kb = cut(rank), ke = cut(rank+1);
                    const uint32_t vb = cut(live-rank-1), ve = cut(live-rank);
                    for (uint32_t i = kb; i < ke; ++i) {
                        const uint32_t id = key_tile(start+i/HD_TILES) + i%HD_TILES;
                        noc_async_read(kc.get_noc_addr(id), kt + i*K_BYTES, K_BYTES);
                    }
                    for (uint32_t i = vb; i < ve; ++i) {
                        const uint32_t id = key_tile(start+i/HD_TILES) + i%HD_TILES;
                        noc_async_read(vc.get_noc_addr(id), vt + i*V_BYTES, V_BYTES);
                    }
                    noc_async_read_barrier();
                    // Nobody can reach panel j+2 before every member has
                    // finished reading j and advertised its next panel.
                    // Only the peer which reserved a CB writes into it.
                    const uint32_t sem = get_semaphore(1 + (phase++ & 1u));
                    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
                    for (uint32_t i = 0; i < live; ++i) {
                        if (i != rank) noc_semaphore_inc(get_noc_addr(px[i], py[i], sem), 1);
                    }
                    noc_async_atomic_barrier();
                    noc_semaphore_wait(ready, live-1);
                    noc_semaphore_set(ready, 0);
                    for (uint32_t j = 1; j < live; ++j) {
                        const uint32_t i = rank+j >= live ? rank+j-live : rank+j;
                        const uint32_t a = cut(i), b = cut(i+1);
                        const uint32_t c0 = cut(live-i-1), d = cut(live-i);
                        const uint32_t remote_k = kt + a*K_BYTES, remote_v = vt + c0*V_BYTES;
                        noc_async_read(get_noc_addr(px[i], py[i], remote_k), remote_k, (b-a)*K_BYTES);
                        noc_async_read(get_noc_addr(px[i], py[i], remote_v), remote_v, (d-c0)*V_BYTES);
                    }
#else
                    const uint32_t half = (HD_TILES / 2) * n;
                    const uint32_t ka = (role - 1) * half, va = (2 - role) * half;
                    for (uint32_t i = 0; i < half; ++i) {
                        const uint32_t ki = ka + i, vi = va + i;
                        const uint32_t k_id = key_tile(start + ki / HD_TILES) + ki % HD_TILES;
                        const uint32_t v_id = key_tile(start + vi / HD_TILES) + vi % HD_TILES;
                        noc_async_read(kc.get_noc_addr(k_id), kt + ki * K_BYTES, K_BYTES);
                        noc_async_read(vc.get_noc_addr(v_id), vt + vi * V_BYTES, V_BYTES);
                    }
                    noc_async_read_barrier();
                    // Read-only rendezvous. A panel can be reused at i+2 only
                    // after seeing i+1 from the peer, by which time its read of
                    // i is complete. Alternate semaphore IDs for that reason.
                    const uint32_t sem = get_semaphore(1 + (phase++ & 1u));
                    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
                    noc_semaphore_inc(get_noc_addr(px, py, sem), 1);
                    noc_async_atomic_barrier();
                    noc_semaphore_wait(ready, 1);
                    noc_semaphore_set(ready, 0);
                    const uint32_t k_from = kt + va * K_BYTES, v_from = vt + ka * V_BYTES;
                    noc_async_read(get_noc_addr(px, py, k_from), k_from, half * K_BYTES);
                    noc_async_read(get_noc_addr(px, py, v_from), v_from, half * V_BYTES);
#endif
                    noc_async_read_barrier();
                } else
#endif
                {
                    for (uint32_t j = start; j < start + n; ++j) {
                        const uint32_t tile = key_tile(j);
                        const uint32_t at = get_write_ptr(CB_K) + (j - start) * HD_TILES * K_BYTES;
                        for (uint32_t i = 0; i < HD_TILES; ++i) {
                            noc_async_read(kc.get_noc_addr(tile + i), at + i * K_BYTES, K_BYTES);
                        }
                    }
                    noc_async_read_barrier();
                }
#ifdef ATTN_TABLE_SHIFTS
                if (!far) {
                    cb_push_back(CB_WIN, reserved);
                }
#else
                if (start == mine.first) {
                    cb_push_back(CB_SH, 2);
                }
                if (!far) {
                    cb_push_back(CB_T, reserved + 1);
                }
#endif
                if (here_last) {
                    cb_push_back(CB_MASK, 1);
                }
                cb_push_back(CB_K, HD_TILES * reserved);
#ifdef ATTN_EXCHANGE_AT
                if (exchange) {
                    cb_push_back(CB_V, HD_TILES * reserved);
                    continue;
                }
#endif
                // the values arrive while the compute kernel works on the scores
                cb_reserve_back(CB_V, HD_TILES * reserved);
                for (uint32_t j = start; j < start + n; ++j) {
                    const uint32_t tile = key_tile(j);
                    const uint32_t at = get_write_ptr(CB_V) + (j - start) * HD_TILES * V_BYTES;
                    for (uint32_t i = 0; i < HD_TILES; ++i) {
                        noc_async_read(vc.get_noc_addr(tile + i), at + i * V_BYTES, V_BYTES);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(CB_V, HD_TILES * reserved);
            }
        }
    }

    if (s == 0) {
        // ---- the sink of heads 3g..3g+2 in every column of rows 0..2 (bf16 -> float32 bits), and the gate rows
        cb_reserve_back(CB_SINK, 1);
        cb_reserve_back(CB_GATE, HD_TILES);
        const uint32_t st = get_write_ptr(CB_SINK), gt = get_write_ptr(CB_GATE);
        const volatile tt_l1_ptr uint16_t* sinks = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scratch + AT_SINK);
        for (uint32_t r = 0; r < G; ++r) {
            const uint32_t h = G * g + r;
            const uint32_t bits = static_cast<uint32_t>(sinks[(h / 16) * 2 * 256 + (h % 16) * 16]) << 16;
            volatile tt_l1_ptr word_t* row = words(st + r * 64);
            for (uint32_t x = 0; x < 16; ++x) {
                row[x] = bits;
                row[256 + x] = bits;
            }
            for (uint32_t i = 0; i < HD_TILES; ++i) {
                const uint32_t tile = GATE_OFFSET + HD_TILES * h + i;          // row 0 of the bundle's tile
                noc_async_read(bundle.get_noc_addr(tile), gt + i * F32_TILE + r * 64, 64);
                noc_async_read(bundle.get_noc_addr(tile, face_q), gt + i * F32_TILE + 1024 + r * 64, 64);
            }
        }
#ifdef ATTN_TWO_ROWS
        const volatile tt_l1_ptr uint16_t* sinks2 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(other + AT_SINK);
        for (uint32_t r = 0; r < G; ++r) {
            const uint32_t h = G * g + r;
            const uint32_t bits = uint32_t(sinks2[(h / 16) * 512 + (h % 16) * 16]) << 16;
            auto* row = words(st + (r + 4) * 64);
            for (uint32_t x = 0; x < 16; ++x) {
                row[x] = bits;
                row[256 + x] = bits;
            }
            for (uint32_t i = 0; i < HD_TILES; ++i) {
                const uint32_t tile = GATE_OFFSET + HD_TILES * h + i;
                noc_async_read(bundle2.get_noc_addr(tile), gt + i * F32_TILE + (4 + r) * 64, 64);
                noc_async_read(bundle2.get_noc_addr(tile, face_q), gt + i * F32_TILE + 1024 + (4 + r) * 64, 64);
            }
        }
#endif
        noc_async_read_barrier();
        cb_push_back(CB_SINK, 1);
        cb_push_back(CB_GATE, HD_TILES);
    }
}
