// SPDX-License-Identifier: MIT
//
// attn_full: how the key tiles of a full-attention visit are split among the workers of a KV head and into chunks.
// The reader and the compute kernel both compute it from the position, so they agree on every count without a
// message. Plain C++ on integers.
//
//   keys     every key up to the position: key tiles 0 .. pos / 32, n = pos / 32 + 1
//   share    partial j of P covers key tiles [n j / P, n (j+1) / P). Chunks within a partial are merged locally.
//   slots    a worker owns consecutive partials. Normally P equals the number of workers. Fixing P keeps the
//            numerical boundaries and the reduction order independent of how many rows share the device.
//   far      a chunk whose keys all lie E or more positions before the position: the relative bias is zero on
//            every key (the reversed table has no column there), so the chunk needs no table window
//
// Original to this repository.

#pragma once

#include <cstdint>

namespace attn_full {

struct Share {
    uint32_t first, count;   // first key tile, key tiles
};

inline uint32_t tiles(int32_t pos) { return static_cast<uint32_t>(pos) / 32 + 1; }

inline Share share(uint32_t n, uint32_t s, uint32_t splits) {
    Share out;
    out.first = n * s / splits;
    out.count = n * (s + 1) / splits - out.first;
    return out;
}

// The reader fetches the page map once for the union of its slots, including when a short prefix leaves
// some slots empty. A worker must send a neutral result for each of its empty slots.
inline Share coverage(uint32_t n, Share slots, uint32_t parts) {
    const uint32_t begin = n * slots.first / parts;
    return {begin, n * (slots.first + slots.count) / parts - begin};
}

// When another partial can follow a short chunk, advance by a complete panel. This keeps double-buffer
// wrap aligned without reading or multiplying padding. For the ordinary one-partial path only the tail is short.
inline uint32_t panel(uint32_t n, uint32_t capacity) {
#ifdef ATTN_FIXED_PARTS
    return capacity;
#else
    return n;
#endif
}

inline uint32_t chunks(uint32_t count, uint32_t max_tiles) { return (count + max_tiles - 1) / max_tiles; }

// Column E-1-pos+32j+c of the reversed table belongs to key 32j+c. The chunk [start, start+n) reads table tiles
// a .. a+n with a = floor((E-1-pos+32 start) / 32).
inline int32_t table_tile(int32_t pos, uint32_t start, uint32_t extent) {
    const int32_t base = static_cast<int32_t>(extent) - 1 - pos + 32 * static_cast<int32_t>(start);
    return base >= 0 ? base / 32 : -((31 - base) / 32);              // floor division
}

// Far: the chunk's last column, E-1-pos+32(start+n)-1, is negative (its last key lies E or more positions back).
inline bool far(int32_t pos, uint32_t start, uint32_t n, uint32_t extent) {
    return static_cast<int32_t>(extent) - 2 - pos + 32 * static_cast<int32_t>(start + n) < 0;
}

}  // namespace attn_full
