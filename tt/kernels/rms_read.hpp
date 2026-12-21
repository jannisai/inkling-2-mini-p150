// SPDX-License-Identifier: MIT
#pragma once

// Publish a column stripe as soon as it is available for the ordered
// sum of squares. The consumer retains the entire row for the projection.
template <uint32_t cb, uint32_t cols, class Address>
inline void read_rms_row(Address address) {
#ifdef RMS_STRIPE
    constexpr uint32_t span = RMS_STRIPE;
#else
    constexpr uint32_t span = cols;
#endif
    static_assert(cols % span == 0);
    for (uint32_t first = 0; first < cols; first += span) {
        cb_reserve_back(cb, span);
        const uint32_t base = get_write_ptr(cb);
        for (uint32_t i = 0; i < span; ++i)
            noc_async_read(address(first + i), base + 4096 * i, 4096);
        noc_async_read_barrier();
        cb_push_back(cb, span);
    }
}
