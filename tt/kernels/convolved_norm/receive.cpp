// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t workers=get_compile_time_arg_val(0), used=2304*sizeof(float), size=3*4096;
    cb_reserve_back(16,3);
    // The producers own [0,used). Only the tail is initialized locally.
    const uint32_t dst=get_write_ptr(16);
    for (uint32_t off=used; off<size; off+=MEM_ZEROS_SIZE) {
        const uint32_t bytes=size-off < MEM_ZEROS_SIZE ? size-off : MEM_ZEROS_SIZE;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE),dst+off,bytes);
    }
    noc_async_read_barrier();
    auto* ready=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(ready,workers);
    noc_semaphore_set(ready,0);
    cb_push_back(16,3);
}
