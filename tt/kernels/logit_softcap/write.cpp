// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

// Define ROW_MAJOR_OUT (INKLING_ROW_LOGITS): the output is a row-major float32 [1, 1, m, V] tensor, one page per row,
// as ttnn.untilize of the tiled output would give it: logit 32 tile + c of row `row` at byte 4 (32 tile + c) of
// that row's page. Compile-time arg 2 is then the page size in bytes, before the accessor args. The halves of the
// last tile past V land in the page's alignment padding (pages are rounded up to the DRAM alignment, 64 bytes).
void kernel_main() {
    constexpr uint32_t nt = get_compile_time_arg_val(0), blocks = get_compile_time_arg_val(1);
#ifdef ROW_MAJOR_OUT
    constexpr uint32_t page = get_compile_time_arg_val(2);
    constexpr auto args = TensorAccessorArgs<3>();
    const auto out = TensorAccessor(args, get_arg_val<uint32_t>(0), page);
#else
    constexpr auto args = TensorAccessorArgs<2>();
    const auto out = TensorAccessor(args, get_arg_val<uint32_t>(0), 4096);
#endif
    for (uint32_t job = get_arg_val<uint32_t>(1); job < get_arg_val<uint32_t>(2); ++job) {
        const uint32_t row = job / blocks, start = 16 * (job % blocks);
        cb_wait_front(2,1);
#ifdef DRAFT_ODD
        const uint32_t src = get_read_ptr(2) + ((row + 1) % 2) * 64;
#else
        const uint32_t src = get_read_ptr(2) + (row % 2) * 64;
#endif
        for (uint32_t t = 0; t < 16 && start+t < nt; ++t) {
#ifdef ROW_MAJOR_OUT
            const uint32_t at = 128 * (start + t);
            noc_async_write(src+256*t, out.get_noc_addr(row, at), 64);
            if (at + 64 < page) {
                noc_async_write(src+256*t+128, out.get_noc_addr(row, at + 64), 64);
            }
#else
            noc_async_write(src+256*t, out.get_noc_addr(start+t, (row/16)*2048 + (row%16)*64), 64);
            noc_async_write(src+256*t+128, out.get_noc_addr(start+t, (row/16)*2048 + 1024 + (row%16)*64), 64);
#endif
        }
        noc_async_write_barrier();
        cb_pop_front(2,1);
    }
}
