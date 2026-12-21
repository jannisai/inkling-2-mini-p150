// SPDX-License-Identifier: MIT
// Expand one token and absolute position into the verifier's fixed addresses.
// Only committed chronological pages are mapped into the sliding ring.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t block = get_compile_time_arg_val(0);
    constexpr uint32_t pages = get_compile_time_arg_val(1);
    constexpr uint32_t pad = ((pages + 7) / 8) * 8;
    constexpr auto desc = TensorAccessorArgs<2>();
    constexpr auto tok = TensorAccessorArgs<desc.next_compile_time_args_offset()>();
    constexpr auto pos = TensorAccessorArgs<tok.next_compile_time_args_offset()>();
    constexpr auto local = TensorAccessorArgs<pos.next_compile_time_args_offset()>();
    const auto control = TensorAccessor(desc, get_arg_val<uint32_t>(0), 64);
    const auto token = TensorAccessor(tok, get_arg_val<uint32_t>(1), 4);
    const auto absolute = TensorAccessor(pos, get_arg_val<uint32_t>(2), 4);
    const auto window = TensorAccessor(local, get_arg_val<uint32_t>(3), (pad+1)*4);
    const uint32_t i = get_arg_val<uint32_t>(4);
    const uint32_t base = get_write_ptr(0);
    const uint32_t offsets = base+128;
    auto* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    auto* table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(offsets);
    noc_async_read(control.get_noc_addr(i), base, 64);
    noc_async_read_barrier();
    const uint32_t p = word[1];
    const uint32_t stop = p / block + 1;
    const uint32_t first = stop > pages ? stop-pages : 0;
    // Keep both single-word writes on the same 64-byte phase as DRAM.
    word[16] = word[2];  // absolute position for global attention
    noc_async_write(base, token.get_noc_addr(0), 4);
    noc_async_write(base+64, absolute.get_noc_addr(0), 4);
    uint32_t page = first % pages;
    for (uint32_t j=0; j<pages; ++j) {
        table[j] = page;
        if (++page==pages) page=0;
    }
    for (uint32_t j=pages; j<pad; ++j) table[j]=0;
    table[pad] = p - first*block;
    noc_async_write(offsets, window.get_noc_addr(0), (pad+1)*4);
    noc_async_write_barrier();
}
