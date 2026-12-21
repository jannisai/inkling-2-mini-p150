// SPDX-License-Identifier: MIT
// row_tail: where a worker's vectors lie in the 8-tile input buffer (the image of its Dest, see compute.cpp), and
// which pieces of a tile-layout row belong to a worker. Shared by read.cpp and write.cpp.
#pragma once
#include <cstdint>

namespace tail {
constexpr uint32_t CB_IN = 0, CB_STAT = 1, CB_RECV = 2, CB_COEFOUT = 3, CB_COEF = 4, CB_RES = 5, CB_H = 6;
constexpr uint32_t SPAN = 12;                    // row tiles per worker: 384 values, 24 pieces of 16
constexpr uint32_t HALF = SPAN / 2;              // each data-movement processor moves the pieces of 6 tiles
constexpr uint32_t PIECE = 64, FACE = 1024, TILE = 4096, VECTOR = 2 * SPAN * PIECE;
// Byte offsets of the vectors in the input buffer.
constexpr uint32_t X = 0, S1 = TILE, S2 = TILE + VECTOR, T0 = 2 * TILE, SKIP = 4 * TILE, Q = 4 * TILE + VECTOR;
constexpr uint32_t E0 = 5 * TILE, W = 7 * TILE, S0 = 7 * TILE + VECTOR;
constexpr uint32_t NORMALIZED = VECTOR;          // in the result tile, behind the residual row
constexpr uint32_t UNIT = VECTOR;                // TAIL_UNIT: in the mix tile, behind the mix
constexpr uint32_t TOTALS = 3 * FACE, TOTALS_BYTES = 512;      // tile 7, slots 24..27: what a worker sends
constexpr uint32_t SCALARS = 3 * FACE, SCALARS_BYTES = 1024;   // tile 1, slots 24..31: what worker 0 sends back
constexpr uint32_t STAMPS = 16;                  // TAIL_STAMPS: clock values per record
constexpr uint32_t MAX_ROWS = 9;                 // x, three history rows, the residual, four residual states

inline uint32_t entry(uint32_t k) { return E0 + TILE * (k / 2) + VECTOR * (k % 2); }
inline uint32_t tap(uint32_t j) { return T0 + TILE * (j / 2) + VECTOR * (j % 2); }

// One row vector of this worker: the buffer address of its float32 tile-layout tensor, the byte offset of the row
// inside a tile face (0 for a [1,1,1,D] row; 64 r for row r of the history), its place in a local buffer.
struct Row {
    uint32_t address, offset, local;
};

// Runtime arguments, the same list for both data-movement kernels.
namespace arg {
constexpr uint32_t RANK = 0, ROW = 1, HISTORY = 2, TAPS = 3, RESIDUAL = 4, QUERY = 5, WEIGHT = 6, RESULT = 7;
constexpr uint32_t STATE_NORM = 8, OUT = 9, OUT_UNIT = 10, STATES = 11, PLACES = 15, RECORDS = 27, MIRROR = 39;
// TAIL_SEQUENCE (row_tail.run_many with rows of one sequence): the convolution's three earlier inputs as (buffer
// address, byte offset of the row in its tile faces) each, whether this row writes the history (its sequence's last
// row), how many groups of its sequence read the history in this program before it is written, whether this group
// is one of them, and the NoC place of the writing group's worker of the same rank.
constexpr uint32_t EARLIER = 28, WRITES = 34, READERS = 35, SIGNALS = 36, WRITER = 37;
}  // namespace arg

// Optional contiguous mirror of the residual and normalized rows. These
// values occupy the unused bottom faces of tiles 0..5 (one tile per rank).
// Each DM owns a contiguous half of one span. Canonical row zero is untouched.
#ifdef TAIL_MIRROR
constexpr uint32_t MIRROR_OFFSET = 2 * FACE;
static_assert(MIRROR_OFFSET + VECTOR <= TILE);
#endif

// Pieces of row tiles [begin, end): tile t carries piece 2(t - first) at the row's offset and the next one a face
// further. `first` is the worker's first tile.
template <typename Args>
inline void each_piece(const Args& args, const Row* rows, uint32_t count, uint32_t first, uint32_t begin, uint32_t end,
                       bool write) {
#ifdef TAIL_MIRROR
    const uint32_t rank = first / SPAN, half = (begin - first) * 2 * PIECE;
    const uint32_t flags = get_arg_val<uint32_t>(arg::MIRROR);
    const uint32_t res = get_arg_val<uint32_t>(arg::RESULT);
    const uint32_t norm = get_arg_val<uint32_t>(arg::STATE_NORM);
#endif
#if defined(TAIL_BANKED) && !defined(TAIL_MIRROR)
    // Interleaved DRAM tensors with the same pages keep tile t on the same bank, at an address that differs by the
    // buffer addresses. The tiles of one processor lie on different banks, so one request state per tile serves
    // the pieces of every row: per piece two address registers and the send. Checked on the first tile; any other
    // placement takes the plain requests below.
    const auto reference = TensorAccessor(args, rows[0].address, TILE);
    bool alike = count > 0 && begin < end;
    for (uint32_t i = 1; alike && i < count; ++i) {
        if (rows[i].address == rows[i - 1].address) {
            continue;
        }
        const uint64_t ours = reference.get_noc_addr(begin, 0), theirs = TensorAccessor(args, rows[i].address, TILE).get_noc_addr(begin, 0);
        alike = (ours >> 32) == (theirs >> 32) &&
                static_cast<uint32_t>(theirs) - static_cast<uint32_t>(ours) == rows[i].address - rows[0].address;
    }
    if (alike) {
        for (uint32_t t = begin; t < end; ++t) {
            const uint64_t base = reference.get_noc_addr(t, 0);
            const uint32_t low = static_cast<uint32_t>(base) - rows[0].address, at = 2 * (t - first) * PIECE;
            if (write) {
                noc_async_write_one_packet_set_state(base, PIECE);
                for (uint32_t i = 0; i < count; ++i) {
                    const uint32_t remote = low + rows[i].address + rows[i].offset;
                    noc_async_write_one_packet_with_state(rows[i].local + at, remote);
                    noc_async_write_one_packet_with_state(rows[i].local + at + PIECE, remote + FACE);
                }
            } else {
                noc_async_read_one_packet_set_state(base, PIECE);
                for (uint32_t i = 0; i < count; ++i) {
                    const uint32_t remote = low + rows[i].address + rows[i].offset;
                    noc_async_read_one_packet_with_state(remote, rows[i].local + at);
                    noc_async_read_one_packet_with_state(remote + FACE, rows[i].local + at + PIECE);
                }
            }
        }
        return;
    }
#endif
    for (uint32_t i = 0; i < count; ++i) {
        const auto row = TensorAccessor(args, rows[i].address, TILE);
#ifdef TAIL_MIRROR
        const uint32_t loc = rows[i].local + half;
        const uint64_t remote = row.get_noc_addr(rank, MIRROR_OFFSET + half);
        if (write) {
            if (rows[i].address == res || (norm && rows[i].address == norm)) {
                noc_async_write(loc, remote, VECTOR / 2);
            }
        } else if (i >= 4) {
#ifdef TAIL_SKIP
            const uint32_t bit = i - 4;
#else
            const uint32_t bit = i - 3;
#endif
            if ((flags >> bit) & 1) {
                noc_async_read(remote, loc, VECTOR / 2);
                continue;
            }
        }
#endif
        for (uint32_t t = begin; t < end; ++t) {
            const uint32_t at = rows[i].local + 2 * (t - first) * PIECE;
            if (write) {
                noc_async_write(at, row.get_noc_addr(t, rows[i].offset), PIECE);
                noc_async_write(at + PIECE, row.get_noc_addr(t, rows[i].offset + FACE), PIECE);
            } else {
                noc_async_read(row.get_noc_addr(t, rows[i].offset), at, PIECE);
                noc_async_read(row.get_noc_addr(t, rows[i].offset + FACE), at + PIECE, PIECE);
            }
        }
    }
}

// The pieces of a bfloat16 row (32 bytes each, half-size faces), from a local buffer.
template <typename Accessor>
inline void write_half_row(const Accessor& row, uint32_t first, uint32_t begin, uint32_t end, uint32_t from) {
#if defined(TAIL_QKV_PANEL)
    // The following projection reads consecutive BF16 rows 0 through 15 in the first two faces.
    const uint32_t shift = get_arg_val<uint32_t>(arg::RECORDS) * (PIECE / 2);
#elif defined(TAIL_ROUTER_PANEL)
    // Across the two faces, logical rows 0..15 occupy physical rows
    // 0,2,...,30. The router and the expert writer use just those rows.
    const uint32_t r = get_arg_val<uint32_t>(arg::RECORDS);
    const uint32_t shift = (r & 7) * PIECE + (r >> 3) * FACE;
#else
    constexpr uint32_t shift = 0;
#endif
    for (uint32_t t = begin; t < end; ++t) {
        noc_async_write(from + 2 * (t - first) * (PIECE / 2), row.get_noc_addr(t, shift), PIECE / 2);
        noc_async_write(from + (2 * (t - first) + 1) * (PIECE / 2), row.get_noc_addr(t, shift + FACE / 2), PIECE / 2);
    }
}

// TAIL_SEQUENCE: the history's readers tell the writer's worker of their rank once this processor's pieces are in
// (semaphore 3 for read.cpp, 4 for write.cpp): a worker reads and writes only its own span, its processor's half.
inline void history_read(uint32_t semaphore) {
#ifdef TAIL_SEQUENCE
    if (get_arg_val<uint32_t>(arg::SIGNALS)) {
        noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(arg::WRITER), get_arg_val<uint32_t>(arg::WRITER + 1),
                                       get_semaphore(semaphore)), 1);
    }
#endif
}

// Whether this processor writes its half of the moved history: always for a row of its own; with TAIL_SEQUENCE only
// the sequence's last row, once the groups that read the history have said so.
inline bool history_free(uint32_t semaphore) {
#ifdef TAIL_SEQUENCE
    if (!get_arg_val<uint32_t>(arg::WRITES)) {
        return false;
    }
    const uint32_t readers = get_arg_val<uint32_t>(arg::READERS);
    if (readers) {
        auto* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(semaphore));
        noc_semaphore_wait(count, readers);
        noc_semaphore_set(count, 0);
    }
#endif
    return true;
}

// The row vectors a worker reads, into the input buffer at `in`.
inline uint32_t input_rows(Row* rows, uint32_t in, uint32_t entries) {
    uint32_t n = 0;
    rows[n++] = {get_arg_val<uint32_t>(arg::ROW), 0, in + X};
#ifdef TAIL_SEQUENCE
    // s0, s1, s2: the rows before this one in its sequence, then the history's rows.
    rows[n++] = {get_arg_val<uint32_t>(arg::EARLIER), get_arg_val<uint32_t>(arg::EARLIER + 1), in + S0};
    rows[n++] = {get_arg_val<uint32_t>(arg::EARLIER + 2), get_arg_val<uint32_t>(arg::EARLIER + 3), in + S1};
    rows[n++] = {get_arg_val<uint32_t>(arg::EARLIER + 4), get_arg_val<uint32_t>(arg::EARLIER + 5), in + S2};
#else
    const uint32_t history = get_arg_val<uint32_t>(arg::HISTORY);
    rows[n++] = {history, 0, in + S0};
    rows[n++] = {history, PIECE, in + S1};
    rows[n++] = {history, 2 * PIECE, in + S2};
#endif
#ifdef TAIL_SKIP
    rows[n++] = {get_arg_val<uint32_t>(arg::RESIDUAL), 0, in + SKIP};
#endif
    for (uint32_t k = 0; k < entries; ++k) {
        rows[n++] = {get_arg_val<uint32_t>(arg::STATES + k), 0, in + entry(k)};
    }
    return n;
}

// The history moves on by one token: [x, s0, s1] become its rows 0, 1 and 2. The pieces are sent from the input
// buffer, which the compute kernel only reads; it stays as it is until the program ends. For the last row of a
// sequence (TAIL_SEQUENCE) s0 and s1 are the rows before it: the history moves on by the sequence's rows.
#ifdef EXTRA_LAG
constexpr uint32_t HISTORY_WRITES = 4;
#else
constexpr uint32_t HISTORY_WRITES = 3;
#endif
inline void history_rows(Row* rows, uint32_t in) {
    const uint32_t history = get_arg_val<uint32_t>(arg::HISTORY);
    rows[0] = {history, 0, in + X};
    rows[1] = {history, PIECE, in + S0};
    rows[2] = {history, 2 * PIECE, in + S1};
#ifdef EXTRA_LAG
    rows[3] = {history, 3 * PIECE, in + S2};
#endif
}

// The float32 result rows: from the result tile at `result` and the mix tile at `mix`.
inline uint32_t output_rows(Row* rows, uint32_t result, uint32_t mix) {
    uint32_t n = 0;
    rows[n++] = {get_arg_val<uint32_t>(arg::RESULT), 0, result};
#ifdef TAIL_NORMALIZED
    rows[n++] = {get_arg_val<uint32_t>(arg::STATE_NORM), 0, result + NORMALIZED};
#endif
#ifndef TAIL_BF16
    rows[n++] = {get_arg_val<uint32_t>(arg::OUT), 0, mix};
#endif
#ifdef TAIL_UNIT
    rows[n++] = {get_arg_val<uint32_t>(arg::OUT_UNIT), 0, mix + UNIT};
#endif
    return n;
}

#if defined(TAIL_FINAL) || defined(TAIL_UNIT)
constexpr uint32_t ROUNDS = 2;                   // a second sum over the row: the norm of the mix
#else
constexpr uint32_t ROUNDS = 1;
#endif
}  // namespace tail
