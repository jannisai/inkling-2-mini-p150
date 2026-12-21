// SPDX-License-Identifier: MIT
// With two data movers the keys rendezvous on counters 1 and 3 and
// the values use 2 and 4. Each side alternates independently. The
// reader and writer use the same runtime peer layout starting at 12.
template <class Accessor>
inline void shared_read(const Accessor& cache, const volatile tt_l1_ptr word_t* pages, uint32_t g, uint32_t start,
                        uint32_t n, uint32_t dst, bool share, uint32_t sem) {
    const uint32_t row = get_arg_val<uint32_t>(12);
    const uint32_t total = n * HD_TILES;
    const uint32_t first = share ? row * total / SHARE_KV : 0;
    const uint32_t end = share ? (row + 1) * total / SHARE_KV : total;
    for (uint32_t i = first; i < end; ++i) {
        const uint32_t tile = key_tile(pages, g, start + i / HD_TILES) + i % HD_TILES;
        noc_async_read(cache.get_noc_addr(tile), dst + i * CACHE_TILE, CACHE_TILE);
    }
    noc_async_read_barrier();
    if (!share) return;
    // The launcher reserves one non-overlapping region per chunk.
    // Reuse the four arrival counters after two rendezvous pairs. To
    // reach a later pair all peers must have left the earlier one.
    for (uint32_t i = 0; i < PEERS; ++i) {
        const uint32_t x = get_arg_val<uint32_t>(13 + i * 4), y = get_arg_val<uint32_t>(14 + i * 4);
        const uint32_t src = dst + first * CACHE_TILE;
        noc_async_write(src, get_noc_addr(x, y, src), (end - first) * CACHE_TILE);
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < PEERS; ++i) {
        const uint32_t x = get_arg_val<uint32_t>(13 + i * 4), y = get_arg_val<uint32_t>(14 + i * 4);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(sem)), 1);
    }
    noc_async_atomic_barrier();
    auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem));
    noc_semaphore_wait(arrived, PEERS);
    noc_semaphore_set(arrived, 0);
}
