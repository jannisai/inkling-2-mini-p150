// SPDX-License-Identifier: MIT
// A cache page contains eight heads, with eight tiles per head.
// Both rings wrap independently at the same physical page boundary.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto access = TensorAccessorArgs<0>();
    const auto key = TensorAccessor(access, get_common_arg_val<uint32_t>(0), 1088);
    const auto value = TensorAccessor(access, get_common_arg_val<uint32_t>(1), 1088);
    const uint32_t start = get_common_arg_val<uint32_t>(2) * 64;
    const uint32_t rank = get_absolute_logical_y() * 11 + get_absolute_logical_x();
    constexpr uint32_t per_ring = 17 * 64;
    for (uint32_t group = 0; group < 5; ++group) {
        cb_wait_front(16, 4);
        uint32_t src = get_read_ptr(16);
        for (uint32_t lane = 0; lane < 4; ++lane) {
            const uint32_t id = rank + 110 * (4 * group + lane);
            if (id >= 2 * per_ring) break;
            uint32_t tile = start + (id >= per_ring ? id - per_ring : id);
            if (tile >= per_ring) tile -= per_ring;
            uint64_t addr = id >= per_ring ? value.get_noc_addr(tile) : key.get_noc_addr(tile);
            noc_async_write(src, addr, 1088);
            src += 1088;
        }
        noc_async_write_barrier();
        cb_pop_front(16, 4);
    }
}
