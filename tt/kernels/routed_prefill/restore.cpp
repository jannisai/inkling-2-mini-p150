// SPDX-License-Identifier: MIT
// Restore selected projected BF16 rows in slot-major order for the weighted reduction.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t bytes = get_compile_time_arg_val(0);
    constexpr uint32_t tokens = get_compile_time_arg_val(1);
    constexpr auto ya = TensorAccessorArgs<2>();
    constexpr auto da = TensorAccessorArgs<ya.next_compile_time_args_offset()>();
    constexpr auto oa = TensorAccessorArgs<da.next_compile_time_args_offset()>();
    const auto y = TensorAccessor(ya, get_arg_val<uint32_t>(0), bytes);
    const auto dest = TensorAccessor(da, get_arg_val<uint32_t>(1), 256);
    const auto out = TensorAccessor(oa, get_arg_val<uint32_t>(2), bytes);
    uint32_t t = get_arg_val<uint32_t>(3);
    const uint32_t end = get_arg_val<uint32_t>(4);
    const uint32_t rows = get_write_ptr(0), plan = get_write_ptr(1);
    const auto* where = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan);
    while (t < end) {
        noc_async_read(dest.get_noc_addr(t/8), plan, 256);
        noc_async_read_barrier();
        invalidate_l1_cache();
        do {
            for (uint32_t k = 0; k < 8; ++k)
                noc_async_read(y.get_noc_addr(where[(t%8)*8+k]), rows+k*bytes, bytes);
            noc_async_read_barrier();
            for (uint32_t k = 0; k < 8; ++k)
                noc_async_write(rows+k*bytes, out.get_noc_addr(k*tokens+t), bytes);
            noc_async_write_barrier();
            ++t;
        } while (t < end && t%8 != 0);
    }
}
