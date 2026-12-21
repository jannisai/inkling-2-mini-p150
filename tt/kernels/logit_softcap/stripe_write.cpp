// SPDX-License-Identifier: MIT
// A vocabulary stripe includes every row of the current verification tile.
// The last partial tile has its own stripe, so padding cannot hide a winner.
#include "api/dataflow/dataflow_api.h"
namespace {
inline uint32_t key_for(uint32_t bits) {
    if ((bits << 1) == 0) return 0x80000000u;
    return (bits >> 31) ? ~bits : bits | 0x80000000u;
}
}
void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr uint32_t count = get_compile_time_arg_val(1);
    constexpr auto fmt = TensorAccessorArgs<2>();
    constexpr uint32_t stride = (8 * rows + 63) & ~63u;
    const uint32_t worker = get_arg_val<uint32_t>(0);
    const uint32_t base = get_arg_val<uint32_t>(1) * 32;
    const uint32_t columns = get_arg_val<uint32_t>(2);
    const uint32_t home_x = get_arg_val<uint32_t>(3), home_y = get_arg_val<uint32_t>(4);
    const uint32_t inbox = get_write_ptr(3);
    const uint32_t mine = inbox + worker * stride;
    auto* pair = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mine);
    cb_wait_front(2,2);
    const auto* packed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(2));
    for (uint32_t r=0; r<rows; ++r) {
        uint32_t best = 0, pos = 0;
        const uint32_t line = (r >> 4) * 512 + (r & 15) * 16;
        for (uint32_t c=0; c<columns; ++c) {
            const uint32_t lane = line + (c >> 4) * 256 + (c & 15);
            const uint32_t val = key_for(packed[lane]);
            const uint32_t index = base + 32 * (packed[lane+1024] & 0x7fffffu) + c;
            if (val > best || (val == best && index < pos)) {
                best = val;
                pos = index;
            }
        }
        pair[2*r] = best;
        pair[2*r+1] = pos;
    }
    cb_pop_front(2,2);
    if (worker) {
        noc_async_write(mine, get_noc_addr(home_x, home_y, mine), stride);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(home_x, home_y, get_semaphore(0)), 1);
        noc_async_atomic_barrier();
        return;
    }
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(ready, count-1);
    noc_semaphore_set(ready, 0);
    invalidate_l1_cache();
    const auto output = TensorAccessor(fmt, get_arg_val<uint32_t>(5), 64);
    const uint32_t dst = get_write_ptr(4);
    for (uint32_t r=0; r<rows; ++r) {
        uint32_t best = 0, pos = 0;
        for (uint32_t i=0; i<count; ++i) {
            const uint32_t offset = i * (stride / 4) + 2*r;
            const uint32_t val = pair[offset];
            if (val > best) {
                pos = pair[offset+1];
                best = val;
            }
        }
        const uint32_t row = dst + r*64;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row) = pos;
        noc_async_write(row, output.get_noc_addr(r), 64);
    }
    noc_async_write_barrier();
}
