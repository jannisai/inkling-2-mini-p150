// SPDX-License-Identifier: MIT
// Split the live rows of one convolution tile into independently
// zero-padded inputs for the full-attention head programs.
#include "api/dataflow/dataflow_api.h"
#include "dispatch.hpp"

void kernel_main() {
    constexpr auto oa=TensorAccessorArgs<0>();
    constexpr uint32_t n=INK_VERIFY_SPAN;
    const auto range=conv_range(0);
    const uint32_t clear=get_write_ptr(7);
    static_assert(MEM_ZEROS_SIZE>=512);
    for (uint32_t f=0; f<4; ++f) noc_async_read(get_noc_addr(MEM_ZEROS_BASE),clear+512*f,512);
    noc_async_read_barrier();
    for (uint32_t col=range.first; col<range.stop; ++col) {
        cb_wait_front(2,1);
        const uint32_t src=get_read_ptr(2);
        for (uint32_t j=0; j<n; ++j) {
            const auto out=TensorAccessor(oa,conv_address(j),4096);
            const uint64_t addr=out.get_noc_addr(col);
            for (uint32_t f=0; f<2; ++f) {
                noc_async_write(src+1024*f+64*j,addr+1024*f,64);
                noc_async_write(clear,addr+1024*f+64,960);
            }
            noc_async_write(clear,addr+2048,2048);
        }
        noc_async_write_barrier();
        cb_pop_front(2,1);
    }
}
