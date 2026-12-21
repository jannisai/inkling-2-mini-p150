// SPDX-License-Identifier: MIT
#pragma once
// One tile row starts at an arbitrary DRAM bank. Transfer that bank's
// consecutive physical pages together, then index them in logical K order.
template <uint32_t columns>
static inline uint32_t ink_activation_tile(uint32_t k) {
#if INK_BANK_READ
    const uint32_t lane=k%8;
    return lane*(columns/8)+(lane < columns%8 ? lane : columns%8)+k/8;
#else
    return k;
#endif
}
