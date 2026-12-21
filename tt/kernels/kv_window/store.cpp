// SPDX-License-Identifier: MIT
// Commit the trailing 17 pages of a padded prompt directly to a BF16
// sliding KV ring. One RISC per tensor. All page offsets are runtime data.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t width = get_compile_time_arg_val(0);
    constexpr uint32_t workers = get_compile_time_arg_val(1);
    constexpr uint32_t tiles = get_compile_time_arg_val(2); // per source head
    constexpr uint32_t cb = get_compile_time_arg_val(3);
    constexpr auto a = TensorAccessorArgs<4>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr uint32_t bytes = 2048, ring = 17, head = 8, heads = 8;
    const auto src = TensorAccessor(a, get_common_arg_val<uint32_t>(0), bytes);
    const auto dst = TensorAccessor(b, get_common_arg_val<uint32_t>(1), bytes);
    const uint32_t lo = get_common_arg_val<uint32_t>(2);
    const uint32_t count = get_common_arg_val<uint32_t>(3);
    const uint32_t origin = get_common_arg_val<uint32_t>(4);
    const uint32_t worker = get_absolute_logical_y() * width + get_absolute_logical_x();
    const uint32_t total = count * head * heads;
    const uint32_t base = get_write_ptr(cb);
    // Each worker has space for at most ceil(17*64/110) = 10 tiles.
    // Consecutive workers address consecutive tiles within a page.
    uint32_t addr = base;
    for (uint32_t j = worker; j < total; j += workers) {
        const uint32_t page = j / (heads * head), h = (j / head) % heads;
        const uint32_t tile = h * tiles + (lo + page) * head + j % head;
        noc_async_read<bytes>(src.get_noc_addr(tile), addr, bytes);
        addr += bytes;
    }
    noc_async_read_barrier();
    addr = base;
    for (uint32_t j = worker; j < total; j += workers) {
        const uint32_t tile = origin * (heads * head) + j;
        constexpr uint32_t span = ring * heads * head;
        noc_async_write(addr, dst.get_noc_addr(tile < span ? tile : tile - span), bytes);
        addr += bytes;
    }
    noc_async_write_barrier();
}
