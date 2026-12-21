// SPDX-License-Identifier: MIT
// Private rollback images. Each worker packs its own columns and uses one
// read barrier followed by one write barrier. Padded rows never enter the
// snapshot. Save and prefix commit use the same column order.
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr auto args = TensorAccessorArgs<1>();
constexpr uint32_t pages = get_compile_time_arg_val(0);
constexpr uint32_t CAPACITY = pages * 4096;
constexpr uint32_t SAVE = 0;
constexpr uint32_t LAGS = 3;
constexpr uint32_t VECTOR = 16 * 4;
constexpr uint32_t CHAIN = LAGS * VECTOR;
constexpr uint32_t HEAD = 8 * VECTOR;

template<bool load>
inline void move_states(uint32_t old, uint32_t live, uint32_t count, bool save, uint32_t keep, uint32_t shift) {
    for (uint32_t n = 0; n < count; ++n) {
        const uint32_t rec = 6 + 4*n;
        const auto state = TensorAccessor(args, get_arg_val<uint32_t>(rec), 4096);
        const uint32_t start = get_arg_val<uint32_t>(rec+1);
        const uint32_t stop = get_arg_val<uint32_t>(rec+2);
        const uint32_t stride = get_arg_val<uint32_t>(rec+3);
        for (uint32_t col = start; col < stop; ++col) {
            if (stride) {
                // A state tile holds eight live head rows. The three lags
                // occupy distinct tiles, with two active faces per tile.
                for (uint32_t lag = 0; lag < LAGS; ++lag) {
                    if constexpr (load) {
                        if (!save && lag >= keep) break;
                        // Lag 3..5 in rows 16..23 of the three history tiles,
                        // lag 6..7 in rows 8..15 of the first two. The image
                        // always contains only the three canonical lags.
                        const uint32_t at = save ? lag : lag+shift;
                        const uint32_t base = at < 3 ? 0 : (at < 6 ? 2048 : 512);
                        const uint64_t addr = state.get_noc_addr(col + (at%3)*stride,base);
                        const uint32_t ptr = (save ? old : live) + lag * 2*HEAD;
                        noc_async_read(addr, ptr, HEAD);
                        noc_async_read(addr + 1024, ptr + HEAD, HEAD);
                    } else {
                        const uint64_t addr = state.get_noc_addr(col + lag * stride);
                        const uint32_t ptr = lag < keep ? live + lag * 2*HEAD : old + (lag-keep) * 2*HEAD;
                        noc_async_write(ptr, addr, HEAD);
                        noc_async_write(ptr + HEAD, addr + 1024, HEAD);
                    }
                }
                old += LAGS * 2*HEAD;
                live += LAGS * 2*HEAD;
            } else {
                // A chain tile keeps the three lags next to each other
                // in each of the two upper faces.
                const uint64_t addr = state.get_noc_addr(col);
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint64_t dst = addr + f*1024;
                    if constexpr (load) {
                        if (save) noc_async_read(dst, old, CHAIN);
                        else if (keep) noc_async_read(dst + shift*VECTOR, live, keep*VECTOR);
                    } else {
                        if (keep) noc_async_write(live, dst, keep*VECTOR);
                        if (keep < LAGS) noc_async_write(old, dst + keep*VECTOR, (LAGS-keep)*VECTOR);
                    }
                    old += CHAIN;
                    live += CHAIN;
                }
            }
        }
    }
}
} // namespace

void kernel_main() {
    const auto image = TensorAccessor(args, get_arg_val<uint32_t>(0), 4096);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const bool save = get_arg_val<uint32_t>(2) == SAVE;
    const uint32_t keep = get_arg_val<uint32_t>(3);
    const uint32_t shift = get_arg_val<uint32_t>(4);
    const uint32_t count = get_arg_val<uint32_t>(5);
    cb_reserve_back(HISTORY_SIDE, 2*pages);
    const uint32_t old = get_write_ptr(HISTORY_SIDE), live = old + CAPACITY;
    if (!save) {
        for (uint32_t p = 0; p < pages; ++p)
            noc_async_read(image.get_noc_addr(first+p), old+p*4096, 4096);
    }
    if (save || keep) move_states<true>(old, live, count, save, keep, shift);
    // A column belongs to only one worker, including every lag of a head.
    // No partially committed state can be observed by a different worker.
    noc_async_read_barrier();
    if (save) {
        for (uint32_t p = 0; p < pages; ++p)
            noc_async_write(old+p*4096, image.get_noc_addr(first+p), 4096);
    } else {
        move_states<false>(old, live, count, false, keep, 0);
    }
    noc_async_write_barrier();
    cb_push_back(HISTORY_SIDE, 2*pages);
}
