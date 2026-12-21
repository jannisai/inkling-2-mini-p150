// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>

// Decode projections store one FP32 row per output. Its two 16-element
// halves are consecutive in a 1x32 tile and 16 rows apart in a 32x32 tile.
// Only the projection uses this stride. History, scratch and weights retain
// their own tile layout.
template <typename Args>
constexpr uint32_t projection_face_bytes(const Args&) {
    constexpr uint32_t page = Args::AlignedPageSize;
    static_assert(page == 128 || page == 4096, "expected a 1x32 or 32x32 FP32 projection tile");
    return page == 128 ? 64 : 1024;
}
