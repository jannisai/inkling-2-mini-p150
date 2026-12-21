// SPDX-License-Identifier: Apache-2.0
#pragma once
// All positions in this predicate count 32-token tiles and include the sink prefix.
// Once even the last key precedes the learned table, global attention adds exactly zero.
static inline bool ink_zero_mask(uint32_t first_query, uint32_t first_key, uint32_t key_tiles) {
    return INK_ZERO_FAR && !INK_WINDOW && first_key >= INK_DUMMY_TILES &&
           first_query >= first_key + key_tiles + (INK_BAND_TILES - 4);
}
