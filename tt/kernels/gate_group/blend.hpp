// SPDX-License-Identifier: MIT
#pragma once
// Vector v of Dest 0 (f), 1 (g), 2 (h), 3 (m) -> Dest 0: (h - tanh(f) h) + tanh(g) m, as tanh_tile(0), tanh_tile(1),
// mul_binary_tile(0, 2, 0), mul_binary_tile(1, 3, 1), sub_binary_tile(2, 0, 0), add_binary_tile(0, 1, 0).
template <int v>
sfpi_inline void blend_vector() {
    dst_reg[v] = ckernel::sfpu::_sfpu_tanh_fp32_accurate_(dst_reg[v]);
    dst_reg[32 + v] = ckernel::sfpu::_sfpu_tanh_fp32_accurate_(dst_reg[32 + v]);
    dst_reg[v] = vFloat(dst_reg[v]) * vFloat(dst_reg[64 + v]);
    dst_reg[32 + v] = vFloat(dst_reg[32 + v]) * vFloat(dst_reg[96 + v]);
    dst_reg[v] = vFloat(dst_reg[64 + v]) - vFloat(dst_reg[v]);
    dst_reg[v] = vFloat(dst_reg[v]) + vFloat(dst_reg[32 + v]);
}

void blend_rows() {
    blend_vector<0>();
    blend_vector<1>();
    blend_vector<8>();
    blend_vector<9>();
}
