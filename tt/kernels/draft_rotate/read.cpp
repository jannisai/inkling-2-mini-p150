// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t pairs = get_compile_time_arg_val(0);
    constexpr auto xi = TensorAccessorArgs<1>();
    constexpr auto ri = TensorAccessorArgs<xi.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xi, get_arg_val<uint32_t>(2), 2048);
    const auto cos = TensorAccessor(ri, get_arg_val<uint32_t>(3), 4096);
    const auto sin = TensorAccessor(ri, get_arg_val<uint32_t>(4), 4096);
    for (uint32_t job = get_arg_val<uint32_t>(0); job < get_arg_val<uint32_t>(1); ++job) {
        cb_reserve_back(0, 2);
        cb_reserve_back(1, 2);
        const uint32_t t = 4 * (job / 2) + (job & 1);
        const uint32_t u = t % (2 * pairs);
        const uint32_t a = get_write_ptr(0), b = get_write_ptr(1);
        noc_async_read(x.get_noc_addr(t), a, 2048);
        noc_async_read(x.get_noc_addr(t + 2), a + 2048, 2048);
        noc_async_read(cos.get_noc_addr(u), b, 4096);
        noc_async_read(sin.get_noc_addr(u), b + 4096, 4096);
        noc_async_read_barrier();
        cb_push_back(0, 2);
        cb_push_back(1, 2);
    }
}
