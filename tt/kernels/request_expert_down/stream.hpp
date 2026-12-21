// SPDX-License-Identifier: MIT
// A complete stripe has 12 gate or 6 down groups. Holding a pair of
// stripes in L1 permits issuing the rest of K before the compute starts
// without allowing a wrap through an unread stripe.
#pragma once
template<uint32_t K, uint32_t Burst, typename Weights>
static inline void stream_expert(const Weights& weights, uint32_t first_page) {
    constexpr uint32_t tiles = 3*K;
    constexpr uint32_t chunk = 3*6*Burst;
    constexpr uint32_t count = tiles/chunk;
    static_assert(count*chunk == tiles && count <= 12);
    cb_reserve_back(1, tiles);
    const uint32_t dst = get_write_ptr(1);
    const uint64_t src = weights.get_noc_addr(first_page);
    constexpr uint32_t bytes = chunk*576;
#if INK_EXPERT_ISSUE == 1
    // Two tags. The remainder can begin its flight before the leading
    // burst is delivered. Both tags are drained before the next stripe.
    noc_async_read_set_trid(1);
    noc_async_read(src, dst, bytes);
    if constexpr (count > 1) {
        noc_async_read_set_trid(2);
        noc_async_read(src+bytes, dst+bytes, tiles*576-bytes);
    }
    noc_async_read_barrier_with_trid(1);
    cb_push_back(1, chunk);
    if constexpr (count > 1) {
        noc_async_read_barrier_with_trid(2);
        cb_push_back(1, tiles-chunk);
    }
#else
    // Issue two bursts ahead. Consumption order remains 6 by 3 tiles.
    for (uint32_t j=0; j<count+1; ++j) {
        if (j<count) {
            noc_async_read_set_trid(1+(j&1));
            noc_async_read(src+j*bytes, dst+j*bytes, bytes);
        }
        if (j) {
            noc_async_read_barrier_with_trid(2-(j&1));
            cb_push_back(1, chunk);
        }
    }
#endif
    noc_async_read_set_trid(0);
}
