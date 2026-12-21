// SPDX-License-Identifier: MIT
// Partition routed rows into single-expert blocks. Each block may use any BFP8 expert
// in the original checkpoint layout, including one already selected by another block.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t tokens = get_compile_time_arg_val(0);
    constexpr uint32_t rows_per_block = get_compile_time_arg_val(1);
    constexpr uint32_t blocks = get_compile_time_arg_val(2);
    constexpr uint32_t wave = get_compile_time_arg_val(3);
    constexpr uint32_t experts = 128;
    constexpr uint32_t slots = 8;
    constexpr uint32_t page = 64 * 4;
    constexpr bool compact = get_compile_time_arg_val(4);
    constexpr auto ia = TensorAccessorArgs<5>();
    constexpr auto wa = TensorAccessorArgs<ia.next_compile_time_args_offset()>();
    constexpr auto da = TensorAccessorArgs<wa.next_compile_time_args_offset()>();
    constexpr auto ba = TensorAccessorArgs<da.next_compile_time_args_offset()>();
    constexpr auto ca = TensorAccessorArgs<ba.next_compile_time_args_offset()>();
    const auto ids = TensorAccessor(ia, get_arg_val<uint32_t>(0), page);
    const auto weights = TensorAccessor(wa, get_arg_val<uint32_t>(1), compact ? page : experts * 4);
    const auto dest = TensorAccessor(da, get_arg_val<uint32_t>(2), page);
    const auto block_ids = TensorAccessor(ba, get_arg_val<uint32_t>(3), wave * 2);
    const auto coefficients = TensorAccessor(ca, get_arg_val<uint32_t>(4), tokens * 4);
    const uint32_t table = get_write_ptr(0), labels = get_write_ptr(1);
    const uint32_t scale = get_write_ptr(2), weights_buf = get_write_ptr(3);
    auto* entries = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table);
    auto* group = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(labels);
    auto* coeff = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scale);
    const auto* dense = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(weights_buf);
    for (uint32_t p = 0; p < tokens / 8; ++p)
        noc_async_read(ids.get_noc_addr(p), table + p * page, page);
    noc_async_read_barrier();
    invalidate_l1_cache();
    uint32_t cursor[experts] = {};
    for (uint32_t i = 0; i < tokens * slots; ++i) ++cursor[entries[i]];
    uint32_t used = 0;
    for (uint32_t e = 0; e < experts; ++e) {
        uint32_t count = cursor[e];
        cursor[e] = used * rows_per_block;
        for (uint32_t n = 0; n < count; n += rows_per_block) group[used++] = e;
    }
    while (used < blocks) group[used++] = 0;
    for (uint32_t t = 0; t < tokens; t += 8) {
        if constexpr (compact) {
            noc_async_read(weights.get_noc_addr(t/8), weights_buf, page);
        } else {
            for (uint32_t j = 0; j < 8; ++j)
                noc_async_read(weights.get_noc_addr(t+j), weights_buf + j*experts*4, experts*4);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t j = 0; j < 8; ++j) {
            // Dense TTNN sums along the ascending expert axis. Preserve that order.
            uint32_t expert_for_slot[slots];
            for (uint32_t k = 0; k < slots; ++k) {
                const uint32_t e = entries[(t+j)*slots + k]*slots + k;
                uint32_t pos = k;
                while (pos && expert_for_slot[pos-1] > e) {
                    expert_for_slot[pos] = expert_for_slot[pos-1];
                    --pos;
                }
                expert_for_slot[pos] = e;
            }
            for (uint32_t k = 0; k < slots; ++k) {
                const uint32_t i = (t+j)*slots + k;
                const uint32_t sorted = expert_for_slot[k];
                const uint32_t e = sorted / slots;
                coeff[k*tokens + t+j] = compact ? (dense[j*slots + sorted%slots] & 0xffffc000u) : dense[j*experts + e];
                entries[i] = cursor[e]++;
            }
        }
    }
    for (uint32_t p = 0; p < tokens/8; ++p)
        noc_async_write(table + p*page, dest.get_noc_addr(p), page);
    for (uint32_t w = 0; w < blocks/wave; ++w)
        noc_async_write(labels + w*wave*2, block_ids.get_noc_addr(w), wave*2);
    for (uint32_t k = 0; k < slots; ++k)
        noc_async_write(scale+k*tokens*4, coefficients.get_noc_addr(k), tokens*4);
    noc_async_write_barrier();
}
