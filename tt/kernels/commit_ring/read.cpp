// SPDX-License-Identifier: MIT
// Walk a pair of head-major FP32 buffers in the tile order of the ring.
// All 110 workers issue the same five four-tile groups. The final partial
// group rereads a valid source tile for the lanes that have no destination.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t pitch = get_compile_time_arg_val(0);
    constexpr auto access = TensorAccessorArgs<1>();
    const auto key = TensorAccessor(access, get_common_arg_val<uint32_t>(0), 4096);
    const auto value = TensorAccessor(access, get_common_arg_val<uint32_t>(1), 4096);
    const uint32_t begin = get_common_arg_val<uint32_t>(2) * 8;
    const uint32_t rank = get_absolute_logical_y() * 11 + get_absolute_logical_x();
    constexpr uint32_t per_ring = 17 * 64;
    for (uint32_t group = 0; group < 5; ++group) {
        cb_reserve_back(0, 4);
        uint32_t dst = get_write_ptr(0);
        for (uint32_t lane = 0; lane < 4; ++lane) {
            uint32_t id = rank + 110 * (4 * group + lane);
            if (id >= 2 * per_ring) id = 0;
            const uint32_t t = id >= per_ring ? id - per_ring : id;
            const uint32_t page = t / 64;
            const uint32_t head = (t / 8) % 8;
            const uint32_t src = head * pitch + begin + page * 8 + (t % 8);
            uint64_t addr = id >= per_ring ? value.get_noc_addr(src) : key.get_noc_addr(src);
            noc_async_read<4096>(addr, dst, 4096);
            dst += 4096;
        }
        noc_async_read_barrier();
        cb_push_back(0, 4);
    }
}
