// SPDX-License-Identifier: MIT
// Write one key-indexed bias row per (head, query). The stock HiFi3 one-hot projection truncates FP32 inputs to ten fraction bits.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t extent = get_compile_time_arg_val(0);
    constexpr uint32_t keys = get_compile_time_arg_val(1);
    constexpr uint32_t heads = get_compile_time_arg_val(2);
    constexpr uint32_t queries = get_compile_time_arg_val(3);
    constexpr bool match_stock = get_compile_time_arg_val(4);
    constexpr uint32_t mask = match_stock ? 0xffffe000u : 0xffffffffu;
    constexpr auto source_args = TensorAccessorArgs<6>();
    constexpr auto output_args = TensorAccessorArgs<source_args.next_compile_time_args_offset()>();
    const auto source = TensorAccessor(source_args, get_arg_val<uint32_t>(0), extent * 4);
    const auto output = TensorAccessor(output_args, get_arg_val<uint32_t>(1), keys * 4);
    const uint32_t position = get_arg_val<uint32_t>(2);
    const uint32_t begin = get_arg_val<uint32_t>(3);
    const uint32_t end = get_arg_val<uint32_t>(4);
    const uint32_t table_addr = get_write_ptr(0);
    const uint32_t row_addr = get_write_ptr(1);
    auto* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_addr);
    const auto* table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table_addr);
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t q = i / heads;
        const uint32_t h = i % heads;
        const uint32_t last = q + position;
        const uint32_t first = last + 1 > extent ? last + 1 - extent : 0;
        noc_async_read(source.get_noc_addr(i), table_addr, extent * 4);
        noc_async_read_barrier();
        invalidate_l1_cache();
        // A zero mode preserves the raw relative lookup. One means unlimited
        // causal context, larger values encode a sliding window plus one.
        constexpr uint32_t mode = get_compile_time_arg_val(5);
        constexpr uint32_t blocked = 0xff7fffffu;
        const uint32_t valid = mode > 1 && last >= mode-1 ? last-(mode-1)+1 : 0;
        for (uint32_t key = 0; key < valid; ++key) row[key] = blocked;
        for (uint32_t key = valid; key < first; ++key) row[key] = 0;
        for (uint32_t key = (first > valid ? first : valid); key <= last; ++key) row[key] = table[last - key] & mask;
        for (uint32_t key = last + 1; key < keys; ++key) row[key] = mode ? blocked : 0;
        noc_async_write(row_addr, output.get_noc_addr(h * queries + q), keys * 4);
        noc_async_write_barrier();
    }
}
