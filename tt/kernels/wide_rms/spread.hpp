// SPDX-License-Identifier: MIT
#pragma once
inline void spread_column0(uint32_t tile_addr, uint32_t n_rows) {
    volatile uint32_t* const tile = reinterpret_cast<volatile uint32_t*>(tile_addr);
    for (uint32_t r = 0; r < n_rows; ++r) {
        volatile uint32_t* const left = tile + (2 * (r >> 4)) * 256 + (r & 15) * 16;
        const uint32_t v = left[0];
        for (uint32_t k = 1; k < 16; ++k) {
            left[k] = v;
        }
        for (uint32_t k = 0; k < 16; ++k) {
            left[256 + k] = v;
        }
    }
}
