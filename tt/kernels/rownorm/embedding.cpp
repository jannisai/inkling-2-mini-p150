// SPDX-License-Identifier: MIT
// Stream a single BF16 token vector directly into the exact row norm's input.
// One core per token. All rows use the same weights and independent output tiles.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t d = get_compile_time_arg_val(2);
    constexpr uint32_t rows = get_compile_time_arg_val(3);
    constexpr auto token_desc = TensorAccessorArgs<4>();
    constexpr auto embedding_desc = TensorAccessorArgs<token_desc.next_compile_time_args_offset()>();
    constexpr auto weight_desc = TensorAccessorArgs<embedding_desc.next_compile_time_args_offset()>();
    constexpr uint32_t tiles = (d + 1023) / 1024;
    constexpr uint32_t f32_tile = 4096;
    static_assert(d % 32 == 0);
    const auto token = TensorAccessor(token_desc, get_arg_val<uint32_t>(0), 4);
    const auto embedding = TensorAccessor(embedding_desc, get_arg_val<uint32_t>(1), 2 * d);
    const auto weight = TensorAccessor(weight_desc, get_arg_val<uint32_t>(2), f32_tile);
    cb_reserve_back(cb_x, tiles);
    cb_reserve_back(cb_w, tiles);
    const uint32_t x = get_write_ptr(cb_x), w = get_write_ptr(cb_w);
    auto* values = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x);
    noc_async_read(token.get_noc_addr(0), x, 4);
    noc_async_read_barrier();
    const uint32_t index = values[0];
    // Host validation normally guarantees the ID is valid. Never address outside the table.
    noc_async_read(embedding.get_noc_addr(index < rows ? index : 0), x, 2 * d);
    for (uint32_t t = 0; t < tiles; ++t) {
        noc_async_read(weight.get_noc_addr(t), w + t * f32_tile, f32_tile);
    }
    for (uint32_t off = 4 * d; off < tiles * f32_tile; off += MEM_ZEROS_SIZE) {
        constexpr uint32_t end = tiles * f32_tile;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), x + off, end - off < MEM_ZEROS_SIZE ? end - off : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    cb_push_back(cb_w, tiles);
    // Reverse order keeps the in-place BF16 -> FP32 expansion disjoint from unread words.
    for (uint32_t i = d / 2; i > 0; --i) {
        const uint32_t pair = values[i - 1];
        values[2 * i - 1] = pair & 0xffff0000u;
        values[2 * i - 2] = pair << 16;
    }
    cb_push_back(cb_x, tiles);
}
