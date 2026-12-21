// SPDX-License-Identifier: MIT
// Replace only complete output tiles of private, trace-resident matrices.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t size = get_compile_time_arg_val(0);
    constexpr uint32_t cols = get_compile_time_arg_val(1);
    constexpr uint32_t pitch = get_compile_time_arg_val(2);
    constexpr auto a = TensorAccessorArgs<3>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto source = TensorAccessor(a, get_arg_val<uint32_t>(0), size);
    const auto dest = TensorAccessor(b, get_arg_val<uint32_t>(1), size);
    const uint32_t first = get_arg_val<uint32_t>(2), end = get_arg_val<uint32_t>(3);
    constexpr uint32_t span = 16;
    const uint32_t tmp = get_write_ptr(0);
    for (uint32_t base = first; base < end; base += span) {
        const uint32_t count = end-base < span ? end-base : span;
        for (uint32_t i=0; i<count; ++i)
            noc_async_read(source.get_noc_addr(base+i), tmp+i*size, size);
        noc_async_read_barrier();
        for (uint32_t i=0; i<count; ++i) {
            const uint32_t index = base+i;
            const uint32_t page = (1+index/cols)*pitch - cols + index%cols;
            noc_async_write(tmp+i*size, dest.get_noc_addr(page), size);
        }
        noc_async_write_barrier();
    }
}
