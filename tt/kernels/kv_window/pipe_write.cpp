// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t nx = get_compile_time_arg_val(0);
constexpr uint32_t cores = get_compile_time_arg_val(1);
constexpr uint32_t live = get_compile_time_arg_val(2);
constexpr uint32_t prior = get_compile_time_arg_val(3);
constexpr uint32_t stride = 16 + prior + live;
constexpr uint32_t batch = 4;
constexpr auto dram = TensorAccessorArgs<4>();
constexpr auto local = TensorAccessorArgs<dram.next_compile_time_args_offset()>();

template<uint32_t per_head, uint32_t base, typename Accessor>
inline void write_pairs(const Accessor& k, const Accessor& v, uint32_t worker) {
    constexpr uint32_t groups = (16 * per_head + cores * batch - 1) / (cores * batch);
    for (uint32_t j = 0; j < groups; ++j) {
        cb_wait_front(16, batch);
        const uint32_t src = get_read_ptr(16);
        for (uint32_t t = 0; t < batch / 2; ++t) {
            const uint32_t idx = worker + (j * (batch / 2) + t) * cores;
            if (idx >= 8 * per_head) continue;
            const uint32_t dst = (idx / per_head) * stride + base + idx % per_head;
            noc_async_write(src + 4096 * t, k.get_noc_addr(dst), 2048);
            noc_async_write(src + 4096 * t + 2048, v.get_noc_addr(dst), 2048);
        }
        noc_async_writes_flushed();
        cb_pop_front(16, batch);
    }
}
}

void kernel_main() {
    const uint32_t worker = nx * get_absolute_logical_y() + get_absolute_logical_x();
    const auto k = TensorAccessor(local, get_common_arg_val<uint32_t>(0), 2048);
    const auto v = TensorAccessor(local, get_common_arg_val<uint32_t>(1), 2048);
    const auto zero = TensorAccessor(dram, get_common_arg_val<uint32_t>(2), 2048);
    const uint32_t buf = get_write_ptr(2);
    for (uint32_t j = worker; j < 128; j += cores) {
        noc_async_read<2048>(zero.get_noc_addr(j), buf + (j / cores) * 2048, 2048);
    }
    noc_async_read_barrier();
    for (uint32_t j = worker; j < 128; j += cores) {
        const uint32_t pos = (j / 16) * stride + j % 16;
        const uint32_t src = buf + (j / cores) * 2048;
        noc_async_write(src, k.get_noc_addr(pos), 2048);
        noc_async_write(src, v.get_noc_addr(pos), 2048);
    }
    write_pairs<live, 16 + prior>(k, v, worker);
    if constexpr (prior) write_pairs<prior, 16>(k, v, worker);
    noc_async_write_barrier();
}
