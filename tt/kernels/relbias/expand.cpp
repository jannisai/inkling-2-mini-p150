// SPDX-License-Identifier: MIT
// Restore absolute tile addresses after projecting only the learned relative window.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t heads = get_compile_time_arg_val(0);
    constexpr int32_t extent_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t tiles = get_compile_time_arg_val(2);
    constexpr uint32_t workers = get_compile_time_arg_val(3);
    constexpr uint32_t grid_x = get_compile_time_arg_val(4);
    constexpr uint32_t hidden = get_compile_time_arg_val(5);
    constexpr auto local_args = TensorAccessorArgs<6>();
    constexpr auto position_args = TensorAccessorArgs<local_args.next_compile_time_args_offset()>();
    constexpr auto output_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
    constexpr uint32_t bytes = 2048;
    const auto input = TensorAccessor(local_args, get_common_arg_val<uint32_t>(0), bytes);
    const auto position = TensorAccessor(position_args, get_common_arg_val<uint32_t>(1));
    const auto output = TensorAccessor(output_args, get_common_arg_val<uint32_t>(2), bytes);
    const uint32_t zero = get_write_ptr(0);
    const uint32_t masked = zero + bytes;
    const uint32_t near = masked + bytes;
    const uint32_t meta = near + bytes;
    noc_async_read(position.get_noc_addr(0), meta, 4);
    auto* zeros = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero);
    auto* penalty = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(masked);
    for (uint32_t word = 0; word < bytes/4; ++word) {
        const uint32_t face = word/128;
        const uint32_t head = (face/2)*16 + (word%128)/8;
        zeros[word] = 0;
        penalty[word] = head < heads ? hidden | (hidden << 16) : 0;
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    const int32_t pos = *reinterpret_cast<volatile tt_l1_ptr int32_t*>(meta);
    const int32_t last = pos >> 5;
    const int32_t first = last - extent_tiles;
    const uint32_t worker = get_absolute_logical_y() * grid_x + get_absolute_logical_x();
    const uint32_t begin = tiles * worker / workers;
    const uint32_t end = tiles * (worker+1) / workers;
    for (uint32_t t = begin; t < end; ++t) {
        const int32_t tile = static_cast<int32_t>(t);
        if (tile >= first && tile <= last) {
            noc_async_read(input.get_noc_addr(tile-first), near, bytes);
            noc_async_read_barrier();
            noc_async_write(near, output.get_noc_addr(t), bytes);
            noc_async_write_barrier();
        } else {
            noc_async_write(tile < first ? zero : masked, output.get_noc_addr(t), bytes);
        }
    }
    noc_async_write_barrier();
}
