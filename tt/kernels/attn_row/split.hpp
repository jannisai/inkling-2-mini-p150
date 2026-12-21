// SPDX-License-Identifier: MIT
//
// attn_row: how the live key tiles of a head are split among its workers and into chunks. The reader and the writer
// both compute it from the position, so they agree on every count without a message. Plain C++ on integers.
//
//   window   the live keys [lo, pos] with lo = max(0, pos - E + 1): key tiles j0 = lo / 32 .. j1 = pos / 32
//   share    worker s of S takes key tiles [j0 + n s / S, j0 + n (s+1) / S), n = j1 - j0 + 1
//   chunks   a worker works through its tiles in chunks of at most MAX_TILES (Dest holds MAX_TILES score tiles and
//            the statistics); every chunk is one partial, and a worker without tiles sends one empty partial
//   partials the partials of a head: worker (g, 0) combines them, worker s writes its own from slot offset(s)

#pragma once

#include <cstdint>

namespace attn_row {

struct Window {
    int32_t lo;
    uint32_t j0, j1, n;
};

struct Share {
    uint32_t first, count, offset;   // first key tile, key tiles, slot of the first partial at worker 0
};

inline Window window(int32_t pos, uint32_t extent) {
    Window w;
    w.lo = pos >= static_cast<int32_t>(extent) - 1 ? pos - static_cast<int32_t>(extent) + 1 : 0;
    w.j0 = static_cast<uint32_t>(w.lo) / 32;
    w.j1 = static_cast<uint32_t>(pos) / 32;
    w.n = w.j1 - w.j0 + 1;
    return w;
}

inline uint32_t chunks(uint32_t count, uint32_t max_tiles) { return count == 0 ? 1 : (count + max_tiles - 1) / max_tiles; }

inline uint32_t count_of(const Window& w, uint32_t s, uint32_t splits) {
    return w.n * (s + 1) / splits - w.n * s / splits;
}

inline Share share(const Window& w, uint32_t s, uint32_t splits, uint32_t max_tiles) {
    Share out;
    out.first = w.j0 + w.n * s / splits;
    out.count = count_of(w, s, splits);
    out.offset = 0;
    for (uint32_t x = 0; x < s; ++x) {
        out.offset += chunks(count_of(w, x, splits), max_tiles);
    }
    return out;
}

inline uint32_t partials(const Window& w, uint32_t splits, uint32_t max_tiles) {
    uint32_t total = 0;
    for (uint32_t x = 0; x < splits; ++x) {
        total += chunks(count_of(w, x, splits), max_tiles);
    }
    return total;
}

// Distribute the original contiguous groups of max_tiles instead of
// splitting the key range at different points. The partial IDs and final
// sum are the same as if one worker had computed the entire KV head.
inline Share panel_share(const Window& w, uint32_t s, uint32_t splits, uint32_t max_tiles) {
    const uint32_t total = chunks(w.n, max_tiles);
    const uint32_t repeated = total / splits;
    const uint32_t extra = total % splits;
    const uint32_t offset = s * repeated + (s < extra ? s : extra);
    const uint32_t mine = repeated + (s < extra ? 1u : 0u);
    const uint32_t begin = offset * max_tiles, end = (offset + mine) * max_tiles;
    if (!mine) return {w.j0 + w.n, 0, total};
    return {w.j0 + begin, (end < w.n ? end : w.n) - begin, offset};
}

}  // namespace attn_row
