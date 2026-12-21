// SPDX-License-Identifier: MIT
//
// attn_row reader: everything worker (g, s) of one request multiplies, in the order the compute kernel takes it.
// See attn_row.py.
//
//   CB_INFO    word 0: key tiles of this worker, 1: 1 if the first of them carries a mask row, 2: 1 if the last does,
//              3: the partials of head g in all (worker (g, 0) combines that many)
//   CB_WINFO   for the writer: word 0 this worker's partials (its chunks), 1 the receive slot of its first partial,
//              2 the partials of head g in all
//   CB_Q, CB_R the query rows and the relative rows of heads 3g .. 3g+2 in rows 0..2 of tiles of their own; R gets
//              zeros in columns 16..31 of those rows. Rows 3..31 are left as they are: every Dest row is an
//              independent product, and only rows 0..2 are used. Once.
//   CB_E0      a column of ones, once, if any key tile needs a mask row
//   per chunk of at most MAX_TILES key tiles (split.hpp):
//     CB_SH, CB_T  the two shift tiles of the position (with the first chunk only: every chunk uses them) and
//                  the table tiles a .. a+n of the chunk's window (zero
//                  tiles outside the table)
//     CB_MASK      the mask row of the window's first key tile (first chunk) and of its last (last chunk), as needed
//     CB_K         the four 32x32 tiles of each key tile (rows of 32 keys, head g, a quarter of the head dimension)
//     CB_V         the same of the values, after everything above has arrived
//   (s == 0)   CB_SINK rows 0..2 = the sink of heads 3g..3g+2 (z units) in every column; CB_GATE tiles 0..3 rows
//              0..2 = the gate's pre-activation of those heads, columns 32i .. 32i+31
//
// Define ATTN_TABLE_SHIFTS=P (decode60 round 23): the table input is the reversed table's 32 column shifts
// (attn_row.py shifted_table_host: shift sigma in tile row sigma, its rows 0..15; tile column u the table columns
// 32(u-1)+sigma .. 32(u-1)+sigma+31). The window of key tile j is then tile a(j)+1 of shift sigma, read straight into
// CB_WIN (rows 0..15: the first half of the tile) in place of the table tiles a..a+n and the shift tiles; faces 2
// and 3 (rows 16..31) of the P pages of CB_WIN are zeroed once, from the zero rows of one tile of the input. The
// compute kernel skips its window products, which give the same values (attn_row.py).
//
// Compile-time args: 0 splits S, 1 extent E, 2 block (64), 3 ring pages, 4 MAX_TILES, 5 gate tile offset,
//                    then TensorAccessorArgs: q, rel, table, k cache, v cache, position, pages, constants, sink, bundle
// Runtime args:      0 g, 1 s, 2.. the ten addresses in the same order (of this worker's request)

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
constexpr uint32_t RING = get_compile_time_arg_val(3);
constexpr uint32_t MAX_TILES = get_compile_time_arg_val(4);
constexpr uint32_t GATE_OFFSET = get_compile_time_arg_val(5);
constexpr auto q_args = TensorAccessorArgs<6>();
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
// Cache payloads are copied verbatim. The compute unpacker consumes
// the CB data format, including each block-float tile's 64-byte header.
#ifdef ATTN_CACHE_BFP8
constexpr uint32_t CACHE_TILE = 1088;
#else
constexpr uint32_t CACHE_TILE = BF16_TILE;
#endif
constexpr uint32_t TABLE_TILES = EXTENT / 32;
constexpr uint32_t SH = 0, BELOW = 64, ABOVE = 96, E0 = 128, ZERO = 129;
// Scratch: the position and the page table, then the four q tiles, the rel tile and the sink tile.
constexpr uint32_t AT_POS = 0, AT_PAGES = 64, AT_Q = 256, AT_R = AT_Q + 4 * BF16_TILE, AT_SINK = AT_R + F32_TILE;
static_assert(RING * 4 <= AT_Q - AT_PAGES, "attn_row: the page table must fit the scratch");

typedef uint32_t __attribute__((may_alias)) word_t;
inline volatile tt_l1_ptr word_t* words(uint32_t address) {
    return reinterpret_cast<volatile tt_l1_ptr word_t*>(address);
}

#ifdef ATTN_WINDOW_ROWS
// A core consumes three of the 24 heads. Read the four aligned BF16
// rows covering its group and the three FP32 rows. Keep the tile offsets
// in scratch so the face copies work even for heads 15, 16 and 17.
template <typename Q, typename R, typename S>
inline void read_group(uint32_t g, uint32_t s, uint32_t scratch, const Q& q, const R& rel, const S& sink) {
    const uint32_t head = g * G;
    const uint32_t start = head & ~1u;
    for (uint32_t row = start; row != start + 4;) {
        const uint32_t end = row < 16 && start + 4 > 16 ? 16 : start + 4;
        const uint32_t bytes = (end - row) * 32;
        const uint32_t offset = row / 16 * 1024 + row % 16 * 32;
        for (uint32_t i = 0; i < HD_TILES; ++i) {
            const uint32_t to = scratch + AT_Q + i * BF16_TILE + offset;
            noc_async_read(q.get_noc_addr(i, offset), to, bytes);
            noc_async_read(q.get_noc_addr(i, offset + 512), to + 512, bytes);
        }
        if (s == 0) noc_async_read(sink.get_noc_addr(0, offset), scratch + AT_SINK + offset, bytes);
        row = end;
    }
    for (uint32_t row = head; row != head + G;) {
        const uint32_t end = row < 16 && head + G > 16 ? 16 : head + G;
        const uint32_t offset = row / 16 * 2048 + row % 16 * 64;
        noc_async_read(rel.get_noc_addr(0, offset), scratch + AT_R + offset, (end - row) * 64);
        row = end;
    }
}
#endif

// The key tile j of head g in a ring cache [pages, KV, BLOCK, 128]: its first of four 32x32 tiles.
inline uint32_t key_tile(const volatile tt_l1_ptr word_t* pages, uint32_t g, uint32_t j) {
    return ((pages[j * 32 / BLOCK] * KV + g) * (BLOCK / 32) + (j * 32 % BLOCK) / 32) * HD_TILES;
}
#ifdef SHARE_KV
// Corresponding workers in a verification own the same KV head and the same
// split. Each fetches a disjoint group of tiles, then forwards the group to its
// peers. Every worker uses the same rule, including at page and ring boundaries.
static_assert(2 <= SHARE_KV && SHARE_KV <= 4);
static_assert(SPLITS >= 1 && EXTENT == 1024 && MAX_TILES == 7);
constexpr uint32_t PEERS = SHARE_KV - 1;
constexpr uint32_t PEER_DATA = AT_SINK + BF16_TILE;

inline void fetch_peer_descriptors(uint32_t scratch) {
    for (uint32_t i = 0; i < PEERS; ++i) {
        const auto pos = TensorAccessor(pos_args, get_arg_val<uint32_t>(15 + 4 * i));
        const auto pages = TensorAccessor(pages_args, get_arg_val<uint32_t>(16 + 4 * i));
        const uint32_t p = scratch + PEER_DATA + 256 * i;
        noc_async_read(pos.get_noc_addr(0), p, 4);
        noc_async_read(pages.get_noc_addr(0), p + 64, (RING * 4 + 63) / 64 * 64);
    }
}

inline bool same_window(uint32_t scratch, const attn_row::Window& w) {
    if (get_arg_val<uint32_t>(12) >= SHARE_KV) return false;
    const auto* mine = words(scratch + AT_PAGES);
    for (uint32_t i = 0; i < PEERS; ++i) {
        const uint32_t p = scratch + PEER_DATA + 256 * i;
        const attn_row::Window other = attn_row::window(static_cast<int32_t>(words(p)[0]), EXTENT);
        if (w.j0 != other.j0 || w.j1 != other.j1) return false;
        const auto* peer = words(p + 64);
        for (uint32_t j = w.j0 / 2; j <= w.j1 / 2; ++j) {
            if (mine[j] != peer[j]) return false;
        }
    }
    return true;
}

#include "peer.hpp"
#endif
}  // namespace

void kernel_main() {
    const uint32_t g = get_arg_val<uint32_t>(0), s = get_arg_val<uint32_t>(1);
    const auto q = TensorAccessor(q_args, get_arg_val<uint32_t>(2), BF16_TILE);
    const auto rel = TensorAccessor(r_args, get_arg_val<uint32_t>(3), F32_TILE);
    const auto table = TensorAccessor(t_args, get_arg_val<uint32_t>(4), F32_TILE);
    const auto kc = TensorAccessor(k_args, get_arg_val<uint32_t>(5), CACHE_TILE);
#ifndef ATTN_DUPLEX
    const auto vc = TensorAccessor(v_args, get_arg_val<uint32_t>(6), CACHE_TILE);
#endif
    const auto position = TensorAccessor(pos_args, get_arg_val<uint32_t>(7));
    const auto page_table = TensorAccessor(pages_args, get_arg_val<uint32_t>(8));
    const auto consts = TensorAccessor(c_args, get_arg_val<uint32_t>(9), F32_TILE);
    const auto sink = TensorAccessor(sink_args, get_arg_val<uint32_t>(10), BF16_TILE);
    constexpr uint32_t face_q = projection_face_bytes(b_args);
    const auto bundle = TensorAccessor(b_args, get_arg_val<uint32_t>(11));

#ifdef ATTN_TWO_ROWS
    const auto q2 = TensorAccessor(q_args, get_arg_val<uint32_t>(12), BF16_TILE);
    const auto rel2 = TensorAccessor(r_args, get_arg_val<uint32_t>(13), F32_TILE);
    const auto position2 = TensorAccessor(pos_args, get_arg_val<uint32_t>(17));
    const auto pages2 = TensorAccessor(pages_args, get_arg_val<uint32_t>(18));
    const auto sink2 = TensorAccessor(sink_args, get_arg_val<uint32_t>(20), BF16_TILE);
    const auto bundle2 = TensorAccessor(b_args, get_arg_val<uint32_t>(21));
#endif
    cb_reserve_back(CB_SCRATCH, 1);
    const uint32_t scratch = get_write_ptr(CB_SCRATCH);
#ifdef SHARE_KV
    fetch_peer_descriptors(scratch);
#endif
    noc_async_read(position.get_noc_addr(0), scratch + AT_POS, 4);
    noc_async_read(page_table.get_noc_addr(0), scratch + AT_PAGES, (RING * 4 + 63) / 64 * 64);
#ifdef ATTN_WINDOW_ROWS
    read_group(g, s, scratch, q, rel, sink);
#else
    for (uint32_t i = 0; i < HD_TILES; ++i) {
        noc_async_read(q.get_noc_addr(i), scratch + AT_Q + i * BF16_TILE, BF16_TILE);
    }
    noc_async_read(rel.get_noc_addr(0), scratch + AT_R, F32_TILE);
    if (s == 0) {
        noc_async_read(sink.get_noc_addr(0), scratch + AT_SINK, BF16_TILE);
    }
#endif
#ifdef ATTN_TWO_ROWS
    const uint32_t other = scratch + AT_SINK + BF16_TILE;
    noc_async_read(position2.get_noc_addr(0), other + AT_POS, 4);
    noc_async_read(pages2.get_noc_addr(0), other + AT_PAGES, (RING * 4 + 63) / 64 * 64);
#ifdef ATTN_WINDOW_ROWS
    read_group(g, s, other, q2, rel2, sink2);
#else
    for (uint32_t i = 0; i < HD_TILES; ++i)
        noc_async_read(q2.get_noc_addr(i), other + AT_Q + i * BF16_TILE, BF16_TILE);
    noc_async_read(rel2.get_noc_addr(0), other + AT_R, F32_TILE);
    if (s == 0) noc_async_read(sink2.get_noc_addr(0), other + AT_SINK, BF16_TILE);
#endif
#elif defined(ATTN_TABLE_SHIFTS)
    // rows 16..31 (zero) of one tile of the shifted table into faces 2/3 of page 0 of CB_WIN
    const uint32_t win_base = get_write_ptr(CB_WIN);
    noc_async_read(table.get_noc_addr((g * SPLITS + s) % (32 * (TABLE_TILES + 1)), F32_TILE / 2),
                   win_base + F32_TILE / 2, F32_TILE / 2);
#endif
    noc_async_read_barrier();
    invalidate_l1_cache();
    const int32_t pos = static_cast<int32_t>(words(scratch + AT_POS)[0]);
    const volatile tt_l1_ptr word_t* pages = words(scratch + AT_PAGES);

    // The live key tiles of the window [lo, pos] and this worker's share of them (split.hpp).
#ifdef ATTN_TWO_ROWS
    // Consecutive queries can straddle a page rotation. Keep the first
    // query's page coordinates and splice in the second query's last page.
    const uint32_t next_pos = words(other + AT_POS)[0];
    const int32_t next = next_pos == uint32_t(pos) ? pos : pos + 1;
    if (next / BLOCK != pos / BLOCK) {
        words(scratch + AT_PAGES)[next / BLOCK] = words(other + AT_PAGES)[next_pos / BLOCK];
    }
    const auto before = attn_row::window(pos, EXTENT);
    const auto after = attn_row::window(next, EXTENT);
    // If the window moves across a tile boundary, preserve the exact
    // distribution over workers and partials of each independent query.
    // With one worker per head, a trailing tile can fit in the same
    // final partial for both queries. All its scores are masked for the
    // earlier row. A change of chunk count or left edge needs two passes.
#ifdef ATTN_WINDOW_EXTEND
#ifndef ATTN_KEEP_PANELS
    static_assert(SPLITS == 1);
#endif
    const bool extend = before.j0 == after.j0 && before.j1 != after.j1 &&
        attn_row::chunks(before.n, MAX_TILES) == attn_row::chunks(after.n, MAX_TILES);
#else
    constexpr bool extend = false;
#endif
    const uint32_t passes = !extend && (before.j0 != after.j0 || before.j1 != after.j1) ? 2 : 1;
#ifdef ATTN_WINDOW_RETAIN
    static_assert(SPLITS == 1);
    const bool retain = after.j0 == before.j0 + 1 && before.j1 == after.j1;
#endif
    for (uint32_t phase = 0; phase < passes; ++phase) {
    const attn_row::Window w = (phase == 0 && !extend) ? before : after;
#else
    const attn_row::Window w = attn_row::window(pos, EXTENT);
#endif
#ifdef SHARE_KV
    const bool share = same_window(scratch, w);
#endif
#ifdef ATTN_KEEP_PANELS
    const attn_row::Share mine = attn_row::panel_share(w, s, SPLITS, MAX_TILES);
    const uint32_t partials = attn_row::chunks(w.n, MAX_TILES);
#else
    const attn_row::Share mine = attn_row::share(w, s, SPLITS, MAX_TILES);
    const uint32_t partials = attn_row::partials(w, SPLITS, MAX_TILES);
#endif
    const uint32_t first = mine.first, count = mine.count, end = first + count;
#ifdef ATTN_TWO_ROWS
    const bool mask_first = count && first == w.j0 && uint32_t(after.lo) != w.j0 * 32;
    const bool mask_last = count && end - 1 == w.j1 && uint32_t(pos) != w.j1 * 32 + 31;
#else
    const bool mask_first = count > 0 && first == w.j0 && (static_cast<uint32_t>(w.lo) & 31u) != 0;
    const bool mask_last = count > 0 && end - 1 == w.j1 && (static_cast<uint32_t>(pos) & 31u) != 31u;
#endif
    cb_reserve_back(CB_INFO, 1);
    {
        volatile tt_l1_ptr word_t* info = words(get_write_ptr(CB_INFO));
        info[0] = count;
        info[1] = mask_first ? 1u : 0u;
        info[2] = mask_last ? 1u : 0u;
        info[3] = partials;
#ifdef ATTN_TWO_ROWS
        info[4] = passes;
#ifdef ATTN_WINDOW_RETAIN
        info[5] = retain;
#endif
#endif
    }
    cb_push_back(CB_INFO, 1);
    cb_reserve_back(CB_WINFO, 1);
    {
        volatile tt_l1_ptr word_t* info = words(get_write_ptr(CB_WINFO));
#ifdef ATTN_KEEP_PANELS
        info[0] = count ? attn_row::chunks(count, MAX_TILES) : 0;
#else
        info[0] = attn_row::chunks(count, MAX_TILES);
#endif
        info[1] = mine.offset;
        info[2] = partials;
#ifdef ATTN_TWO_ROWS
        info[7] = passes;
#ifdef ATTN_WINDOW_RETAIN
        info[8] = retain && phase != 0;
#endif
#endif
#ifdef ATTN_DUPLEX
        info[3] = scratch + AT_PAGES;
        info[4] = first;
        info[5] = count;
#ifdef SHARE_KV
        info[6] = share;
#endif
#endif
    }
    cb_push_back(CB_WINFO, 1);

    if (count > 0) {
#if defined(ATTN_TABLE_SHIFTS) && !defined(ATTN_TWO_ROWS)
        // ---- once: faces 2/3 of the other pages of CB_WIN from page 0 (complete at the next read barrier)
        {
            const uint64_t zeros = get_noc_addr(win_base + F32_TILE / 2);
            for (uint32_t p = 1; p < WIN_PAGES; ++p) {
                noc_async_read(zeros, win_base + p * F32_TILE + F32_TILE / 2, F32_TILE / 2);
            }
        }
#endif
        const uint32_t chunks = attn_row::chunks(count, MAX_TILES);
#ifdef ATTN_WINDOW_FAN
        // One shared table slice for the eight heads of this pair of
        // queries. Reserve both passes without wrapping a peer's input.
        static_assert(SPLITS == 1 && KV == 8);
        const uint32_t x0 = get_arg_val<uint32_t>(22), y0 = get_arg_val<uint32_t>(23);
#ifdef ATTN_WINDOW_RETAIN
        // Both queries use the same table origin and shifts. Transfer their
        // union once, even when the second one adds a tile at the right.
        const uint32_t span = phase == 0 ? after.j1 + 1 - before.j0 : 0;
        constexpr uint32_t pages_now = WIN_PAGES;
        if (phase == 0) cb_reserve_back(CB_WIN, pages_now);
#else
        const uint32_t span = count;
        const uint32_t pages_now = chunks * MAX_TILES;
        cb_reserve_back(CB_WIN, pages_now);
#endif
        const uint32_t lo = span * g / KV, hi = span * (g + 1) / KV;
        const uint32_t base_win = get_write_ptr(CB_WIN);
        auto fetch_table = [&]() {
            for (uint32_t i = lo; i < hi; ++i) {
                const int32_t offset = int32_t(EXTENT) - 1 + 32 * int32_t(first + i);
                for (uint32_t r = 0; r < 2; ++r) {
                    const int32_t shift = offset - (r == 0 ? pos : next);
                    const int32_t u = (shift >> 5) + 1;
                    const uint32_t row = (uint32_t(shift) & 31u) * (TABLE_TILES + 1);
                    const uint64_t from = u >= 0 && u <= int32_t(TABLE_TILES)
                        ? table.get_noc_addr(row + uint32_t(u)) : consts.get_noc_addr(ZERO);
                    noc_async_read(from, base_win + i * F32_TILE + r * F32_TILE / 2, F32_TILE / 2);
                }
            }
        };
#endif
#ifndef SHARE_KV
        auto read_keys = [&](uint32_t begin, uint32_t tiles, uint32_t reserved) {
#ifdef ATTN_WINDOW_RETAIN
            if (retain && phase != 0) return;
#endif
            cb_reserve_back(CB_K, HD_TILES * reserved);
            for (uint32_t j = 0; j < tiles; ++j) {
                const uint32_t tile = key_tile(pages, g, begin + j);
                const uint32_t at = get_write_ptr(CB_K) + j * HD_TILES * CACHE_TILE;
                for (uint32_t i = 0; i < HD_TILES; ++i) {
                    noc_async_read(kc.get_noc_addr(tile + i), at + i * CACHE_TILE, CACHE_TILE);
                }
            }
        };
#endif
#ifdef ATTN_WINDOW_PIPE
        // The first keys and the bias table are independent of local query
        // packing. Both reads finish at the barrier before multicast.
        read_keys(first, count < MAX_TILES ? count : MAX_TILES, MAX_TILES);
        fetch_table();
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
            const uint32_t h = G * g + r, src = h/16*512 + h%16*16;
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
        if (mask_first || mask_last) {
            cb_reserve_back(CB_E0, 1);
#ifdef ATTN_WINDOW_PIPE
            // The selectors multiply the two mask rows in the upper and
            // lower halves. All other coefficients in the tile are zero.
            auto* e = words(get_write_ptr(CB_E0));
            for (uint32_t i = 0; i < 1024; i += 16) {
#pragma GCC unroll 16
                for (uint32_t j = 0; j < 16; ++j) e[i+j] = 0;
            }
            for (uint32_t r = 0; r < G; ++r) {
                e[r*16] = 0x3f800000;
                e[(4+r)*16+256] = 0x3f800000;
            }
#else
            noc_async_read(consts.get_noc_addr(E0), get_write_ptr(CB_E0), F32_TILE);
            noc_async_read_barrier();
#ifdef ATTN_TWO_ROWS
            invalidate_l1_cache();
            for (uint32_t r = 4; r < 7; ++r) {
                auto* one = words(get_write_ptr(CB_E0) + r * 64);
                one[0] = 0;
                one[16 * 16] = 0x3f800000;
            }
#endif
#endif
            cb_push_back(CB_E0, 1);
        }

#ifndef ATTN_TABLE_SHIFTS
        // ---- once: the two shift tiles of the position (the same for every chunk), handed over with the first
        // chunk's operands
        {
            const uint32_t shift = static_cast<uint32_t>(static_cast<int32_t>(EXTENT) - 1 - pos) & 31u;
            cb_reserve_back(CB_SH, 2);
            noc_async_read(consts.get_noc_addr(SH + 2 * shift), get_write_ptr(CB_SH), F32_TILE);
            noc_async_read(consts.get_noc_addr(SH + 2 * shift + 1), get_write_ptr(CB_SH) + F32_TILE, F32_TILE);
        }
#endif

        // ---- per chunk: the window's table tiles and mask rows, the keys; then the values
#ifdef ATTN_WINDOW_FAN
#ifndef ATTN_WINDOW_PIPE
        fetch_table();
#endif
        noc_async_read_barrier();
#ifdef ATTN_WINDOW_RETAIN
        if (phase == 0) {
#endif
        const uint32_t signal = get_semaphore(2 + phase);
        if (lo < hi) {
            const uint32_t src = base_win + lo * F32_TILE, bytes = (hi-lo) * F32_TILE;
#if ATTN_WINDOW_FAN == 1
            const auto peers = get_noc_multicast_addr(x0, y0, x0 + 3, y0 + 1, src);
            noc_async_write_multicast_loopback_src(src, peers, bytes, KV);
#else
            for (uint32_t j = 1; j < KV; ++j) {
                noc_async_write(src, get_noc_addr(x0 + (g+j)%4, y0 + (g+j)%KV/4, src), bytes);
            }
#endif
            noc_async_write_barrier();
        }
        for (uint32_t j = 1; j < KV; ++j) {
            noc_semaphore_inc(get_noc_addr(x0 + (g+j)%4, y0 + (g+j)%KV/4, signal), 1);
        }
        auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(signal);
        noc_semaphore_wait(arrived, KV - 1);
        noc_semaphore_set(arrived, 0);
        noc_async_atomic_barrier();
        cb_push_back(CB_WIN, pages_now);
#ifdef ATTN_WINDOW_RETAIN
        }
#endif
#endif
        for (uint32_t c = 0; c < chunks; ++c) {
            const uint32_t start = first + c * MAX_TILES;
            const uint32_t n = end - start < MAX_TILES ? end - start : MAX_TILES;
#ifdef ATTN_WINDOW_FAN
            constexpr uint32_t reserved = MAX_TILES;
#else
            // Column E-1-pos+32j+x of the reversed table is column shift + x of table tiles a(j), a(j)+1.
            const int32_t base = static_cast<int32_t>(EXTENT) - 1 - pos + 32 * static_cast<int32_t>(start);
            const int32_t a = base >> 5;                                 // floor: arithmetic shift
#ifdef ATTN_TABLE_SHIFTS
            // the window of key tile start+i: tile a+i+1 of shift base mod 32 (zero outside -1 <= a+i < E/32)
            const uint32_t sigma = static_cast<uint32_t>(base) & 31u;
#ifdef ATTN_TWO_ROWS
            constexpr uint32_t reserved = MAX_TILES;
#else
            const uint32_t reserved = n;
#endif
            cb_reserve_back(CB_WIN, reserved);
            for (uint32_t i = 0; i < n; ++i) {
                const int32_t u = a + static_cast<int32_t>(i) + 1;
                const uint64_t src = (u >= 0 && u <= static_cast<int32_t>(TABLE_TILES))
                                         ? table.get_noc_addr(sigma * (TABLE_TILES + 1) + static_cast<uint32_t>(u))
                                         : consts.get_noc_addr(ZERO);
                noc_async_read(src, get_write_ptr(CB_WIN) + i * F32_TILE, F32_TILE / 2);
#ifdef ATTN_TWO_ROWS
                const int32_t next_base = base - (next - pos);
                const int32_t col = (next_base >> 5) + int32_t(i) + 1;
                const uint32_t row_shift = (uint32_t(next_base) & 31u) * (TABLE_TILES + 1);
                const uint64_t other_src = (col >= 0 && col <= int32_t(TABLE_TILES))
                    ? table.get_noc_addr(row_shift + uint32_t(col)) : consts.get_noc_addr(ZERO);
                noc_async_read(other_src, get_write_ptr(CB_WIN) + i*F32_TILE + F32_TILE/2, F32_TILE/2);
#endif
            }
#else
            const uint32_t reserved = n;
            cb_reserve_back(CB_T, n + 1);
            for (uint32_t i = 0; i <= n; ++i) {
                const int32_t x = a + static_cast<int32_t>(i);
                const uint64_t src = (x >= 0 && x < static_cast<int32_t>(TABLE_TILES))
                                         ? table.get_noc_addr(static_cast<uint32_t>(x)) : consts.get_noc_addr(ZERO);
                noc_async_read(src, get_write_ptr(CB_T) + i * F32_TILE, F32_TILE);
            }
#endif
#endif  // ATTN_WINDOW_FAN
            const bool here_first = mask_first && c == 0, here_last = mask_last && c + 1 == chunks;
            if (here_first || here_last) {
                cb_reserve_back(CB_MASK, 2);
                uint32_t at = get_write_ptr(CB_MASK);
#ifdef ATTN_TWO_ROWS
                for (uint32_t which = 0; which < 2; ++which) {
                    if (!(which ? here_last : here_first)) continue;
                    // E0 selects row 0 or 16. At a tile crossing, one
                    // query can mask out every key of this boundary tile.
                    noc_async_read(consts.get_noc_addr(ZERO), at, F32_TILE);
                    at += F32_TILE;
                }
#else
                if (here_first) {
                    noc_async_read(consts.get_noc_addr(BELOW + (static_cast<uint32_t>(w.lo) & 31u)), at, F32_TILE);
                    at += F32_TILE;
                }
                if (here_last) {
                    noc_async_read(consts.get_noc_addr(ABOVE + (static_cast<uint32_t>(pos) & 31u)), at, F32_TILE);
                }
#endif
            }
#ifdef SHARE_KV
            cb_reserve_back(CB_K, HD_TILES * reserved);
            shared_read(kc, pages, g, start, n, get_write_ptr(CB_K), share, 1 + 2 * (c & 1));
#else
#ifdef ATTN_WINDOW_PIPE
            if (c != 0) read_keys(start, n, reserved);
#else
            read_keys(start, n, reserved);
#endif
            noc_async_read_barrier();
#endif
#ifdef ATTN_TABLE_SHIFTS
#ifndef ATTN_WINDOW_FAN
            cb_push_back(CB_WIN, reserved);
#endif
#else
            if (c == 0) {
                cb_push_back(CB_SH, 2);
            }
            cb_push_back(CB_T, n + 1);
#endif
            if (here_first || here_last) {
#ifdef ATTN_TWO_ROWS
                uint32_t at = get_write_ptr(CB_MASK);
                for (uint32_t edge = 0; edge < 2; ++edge) {
                    if (!(edge ? here_last : here_first)) continue;
                    const int32_t tile = int32_t((edge ? w.j1 : w.j0) * 32);
                    for (int32_t x = 0; x < 32; ++x) {
                        const uint32_t f = (x/16)*256 + x%16;
                        auto* v = words(at);
                        if (edge ? tile+x > pos : tile+x < before.lo) v[f] = 0xc6800000u;
                        if (edge ? tile+x > next : tile+x < after.lo) v[f+512] = 0xc6800000u;
                    }
                    at += F32_TILE;
                }
#endif
#ifdef ATTN_TWO_ROWS
                cb_push_back(CB_MASK, 2);
#else
                cb_push_back(CB_MASK, (here_first ? 1 : 0) + (here_last ? 1 : 0));
#endif
            }
#ifdef ATTN_WINDOW_RETAIN
            if (!retain || phase == 0)
#endif
            cb_push_back(CB_K, HD_TILES * reserved);
#ifndef ATTN_DUPLEX
            // the values arrive while the compute kernel works on the scores
            cb_reserve_back(CB_V, HD_TILES * reserved);
#ifdef SHARE_KV
            shared_read(vc, pages, g, start, n, get_write_ptr(CB_V), share, 2 + 2 * (c & 1));
#else
            for (uint32_t j = start; j < start + n; ++j) {
                const uint32_t tile = key_tile(pages, g, j);
                const uint32_t at = get_write_ptr(CB_V) + (j - start) * HD_TILES * CACHE_TILE;
                for (uint32_t i = 0; i < HD_TILES; ++i) {
                    noc_async_read(vc.get_noc_addr(tile + i), at + i * CACHE_TILE, CACHE_TILE);
                }
            }
            noc_async_read_barrier();
#endif
            cb_push_back(CB_V, HD_TILES * reserved);
#endif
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
        const auto* s2 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(other + AT_SINK);
        for (uint32_t r = 0; r < G; ++r) {
            const uint32_t h = G * g + r;
            const uint32_t bits = uint32_t(s2[h/16*512 + h%16*16]) << 16;
            auto* vector = words(st + (r + 4) * 64);
            for (uint32_t x = 0; x < 16; ++x) vector[x] = vector[x+256] = bits;
            for (uint32_t i = 0; i < HD_TILES; ++i) {
                const uint32_t tile = GATE_OFFSET + h * HD_TILES + i;
                const uint32_t dest = gt + i * F32_TILE + (r + 4) * 64;
                noc_async_read(bundle2.get_noc_addr(tile), dest, 64);
                noc_async_read(bundle2.get_noc_addr(tile, face_q), dest + 1024, 64);
            }
        }
#endif
        noc_async_read_barrier();
        cb_push_back(CB_SINK, 1);
        cb_push_back(CB_GATE, HD_TILES);
    }
#ifdef ATTN_TWO_ROWS
    }
#endif
}
