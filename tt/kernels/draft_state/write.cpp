// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto fp = TensorAccessorArgs<0>();
    constexpr auto bf = TensorAccessorArgs<fp.next_compile_time_args_offset()>();
    const uint32_t t = get_arg_val<uint32_t>(0);
#ifdef LAST_OFFER
    constexpr uint32_t n = 1;
#else
    constexpr uint32_t n = 2;
#endif
    cb_wait_front(2, n);
    for (uint32_t i=0; i<n; ++i) {
        const auto dst = TensorAccessor(bf, get_arg_val<uint32_t>(5+i), 2048);
        const uint32_t src = get_read_ptr(2) + 2048*i;
        // Clear the unused rows before a later operator can see this tile.
        const uint64_t zero = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t f=0; f<2; ++f)
            noc_async_read(zero, src + f*512 + 32, 480);
        static_assert(MEM_ZEROS_SIZE >= 512);
        noc_async_read(zero, src + 1024, 512);
        noc_async_read(zero, src + 1536, 512);
        noc_async_read_barrier();
        noc_async_write(src, dst.get_noc_addr(t), 2048);
    }
    noc_async_write_barrier();
    cb_pop_front(2, n);
}
