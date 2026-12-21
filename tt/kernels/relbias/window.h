// SPDX-License-Identifier: MIT
//
// relbias: the index and layout arithmetic of the reader, as plain C++ on memory, so that the same code runs in
// the kernel and on the host.
//
// What the program computes (see relbias.py):   mask[h, t] for head h and key slot t of the cache,
//
//     d = pos - t                              distance of the key from the current token
//     0 <= d < E :   bias(h, d) = sum_k R[h, k] * P[k, d]          the learned relative bias
//     otherwise  :   no bias, and the slot is hidden when t > pos, or (sliding layers) when d >= E
//
// The matmul unit does the dot products. Per 32-slot output tile it gets
//
//     A  [32, 32]   row h = R[h, 0..15], then a 1.0 in column 16            (the same tile for every output tile)
//     B  [32, 32]   row k < 16 = P[k, pos - t] for the tile's 32 slots t, zero where there is no bias
//                   row 16     = 0 for a visible slot, MASK for a hidden one
//
// so (A @ B)[h, t] = bias + mask value: the 1.0 column adds the mask row inside the same matrix product.
//
// The table is stored with its columns reversed, T[k, c] = P[k, E - 1 - c]. Then the source column of slot t is
// c = t + (E - 1 - pos): it grows with t, and the 32 slots of an output tile read a 32-column WINDOW of the table
// that only shifts with the position. A window spans at most two table tiles, and within a row each 16-column
// half of the output is at most two contiguous runs of the source. No per-element index is computed.
//
// Tile layout (tt-metal): four 16x16 faces, row-major inside a face. Element (r, c) of a tile is in face
// 2 * (r / 16) + (c / 16) at index 16 * (r % 16) + (c % 16): 256 elements per face.
//
// The operands are either bfloat16 or float32 tiles (the program has both forms, see relbias.py), so the code is
// written for an element type T = uint16_t or uint32_t: it only moves bit patterns.

#pragma once

#include <cstdint>

namespace relbias {

constexpr uint32_t FACE = 256;                 // elements per face
constexpr uint32_t HALF_TILE = 2 * FACE;       // faces 0 and 1: rows 0..15 of a tile, all 32 columns
constexpr uint32_t K_ROWS = 16;                // table rows = values per head in R
constexpr uint32_t MASK_ROW = 16;              // row of B (and column of A) that carries the mask

enum Mode : uint32_t { SLIDING = 0, FULL = 1 };

// Zeroes `count` elements with 32-bit stores. The tiles are word-aligned and `count` elements are a whole number
// of words; the word type may alias the element view of the same memory.
typedef uint32_t __attribute__((may_alias)) word_t;
template <typename T>
inline void zero(volatile T* p, uint32_t count) {
    volatile word_t* const w = reinterpret_cast<volatile word_t*>(p);
    const uint32_t words = count * sizeof(T) / 4;
    for (uint32_t i = 0; i < words; ++i) {
        w[i] = 0;
    }
}

// What one output tile needs from the table.
struct Plan {
    int32_t lo;        // table column of the tile's first slot (may be negative or >= E)
    int32_t tile[2];   // table tiles to load into the two halves of the scratch, -1 for "outside the table"
    uint32_t shift;    // first source column inside scratch half 0: 0..31
};

// pos: position of the current token (>= 0). out_tile: index of the 32-slot output tile. extent: E, a multiple of 32.
inline Plan plan(int32_t pos, uint32_t out_tile, uint32_t extent) {
    Plan p;
    p.lo = static_cast<int32_t>(32u * out_tile) + static_cast<int32_t>(extent) - 1 - pos;
    const int32_t first = p.lo >> 5;                                   // floor(lo / 32): arithmetic shift
    p.shift = static_cast<uint32_t>(p.lo) & 31u;                       // lo - 32 * first
    const int32_t n = static_cast<int32_t>(extent / 32u);
    p.tile[0] = (first >= 0 && first < n) ? first : -1;
    p.tile[1] = (p.shift != 0 && first + 1 >= 0 && first + 1 < n) ? first + 1 : -1;   // not touched when shift == 0
    return p;
}

// The A tile in place: keeps R (rows 0..heads-1, columns 0..15), writes 1.0 (`one`: its bits in the element type)
// into column 16 of those rows and zero everywhere else, so nothing the producer left in the padding takes part
// in the product.
template <typename T>
inline void patch_a(volatile T* a, uint32_t heads, T one) {
    for (uint32_t r = 0; r < 32; ++r) {
        volatile T* const left = a + 2 * (r >> 4) * FACE + 16 * (r & 15);    // columns 0..15
        volatile T* const right = left + FACE;                              // columns 16..31
        if (r < heads) {
            right[0] = one;
            for (uint32_t c = 1; c < 16; ++c) {
                right[c] = 0;
            }
        } else {
            for (uint32_t c = 0; c < 16; ++c) {
                left[c] = 0;
                right[c] = 0;
            }
        }
    }
}

// The B tile of one output tile.
//   halves  two half tiles (faces 0 and 1 of table tiles p.tile[0] and p.tile[1]); a half whose tile is -1 is
//           not read: its part of the window is zero
//   b       the output: a full tile
//   mask    bits written into row 16 for a hidden slot
template <typename T>
inline void build_b(const volatile T* halves, const Plan& p, volatile T* b, uint32_t mode, T mask, uint32_t extent) {
    // ---- rows 0..15: the window. Source column 16 * g + i of scratch row k is halves[g * FACE + 16 * k + i]
    //      (g = 0, 1: the two faces of half 0; g = 2, 3: half 1), i.e. the 16-column segments are FACE apart.
    const uint32_t i0 = p.shift & 15u;                 // offset inside the first source segment
    const uint32_t n1 = 16u - i0;                      // values taken from it; the rest come from the next segment
    const bool outside = p.tile[0] < 0 && p.tile[1] < 0;   // no slot of this tile has a bias: about half the tiles
    if (outside) {
        zero(b, 2 * FACE);                             // faces 0 and 1
    }
    for (uint32_t f = 0; f < 2 && !outside; ++f) {     // the two 16-column halves of the output rows
        const uint32_t g = (p.shift + 16u * f) >> 4;   // first source segment: 0..2
        const bool have1 = p.tile[g >> 1] >= 0;
        const bool have2 = n1 < 16u && p.tile[(g + 1) >> 1] >= 0;
        const volatile T* const s1 = halves + g * FACE + i0;
        const volatile T* const s2 = halves + (g + 1) * FACE;
        volatile T* const d0 = b + f * FACE;
        for (uint32_t k = 0; k < K_ROWS; ++k) {
            volatile T* const d = d0 + 16 * k;
            for (uint32_t i = 0; i < n1; ++i) {
                d[i] = have1 ? s1[16 * k + i] : static_cast<T>(0);
            }
            for (uint32_t i = n1; i < 16u; ++i) {
                d[i] = have2 ? s2[16 * k + (i - n1)] : static_cast<T>(0);
            }
        }
    }
    // ---- rows 16..31: the mask row, then zeros
    volatile T* const low = b + 2 * FACE;              // faces 2 and 3
    zero(low, 2 * FACE);
    for (uint32_t c = 0; c < 32; ++c) {
        const int32_t col = p.lo + static_cast<int32_t>(c);            // table column of this slot
        // col < E  <=>  the slot is not in the future;  col >= 0  <=>  it is inside the window
        const bool visible = col < static_cast<int32_t>(extent) && (mode == FULL || col >= 0);
        if (!visible) {
            low[(c >> 4) * FACE + (c & 15)] = mask;                    // row 16 = row 0 of faces 2 and 3
        }
    }
}

}  // namespace relbias
