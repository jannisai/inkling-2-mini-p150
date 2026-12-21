// SPDX-License-Identifier: MIT
// One bounded transfer per worker into that worker's next QKV weight CB.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    static_assert(rows > 0 && rows <= 72 && rows % 6 == 0);
    constexpr uint32_t bytes = get_compile_time_arg_val(1);
    static_assert(bytes == 1088 || bytes == 576);
    constexpr auto access = TensorAccessorArgs<2>();
    const uint32_t stagger = get_arg_val<uint32_t>(3);
    const uint32_t begin = get_timestamp_32b();
    // Give the other workers' short reads a head start on the same banks.
    while (get_timestamp_32b() - begin < stagger) {}
    const auto weight = TensorAccessor(access, get_arg_val<uint32_t>(0), bytes);
    const uint64_t src = weight.get_noc_addr(get_arg_val<uint32_t>(1));
    noc_async_read(src, get_arg_val<uint32_t>(2), 4 * bytes * rows);
    noc_async_read_barrier();
}
