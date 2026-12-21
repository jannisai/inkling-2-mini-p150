// SPDX-License-Identifier: MIT
// One pair of tiles per logical index. Read current rows in FP32, then the
// chronological suffix of an optional BFP8 ring. Transfers never cross a page.
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t nx = get_compile_time_arg_val(0);
constexpr uint32_t cores = get_compile_time_arg_val(1);
constexpr uint32_t src_stride = get_compile_time_arg_val(2);
constexpr uint32_t start = get_compile_time_arg_val(3);
constexpr uint32_t live = get_compile_time_arg_val(4);
constexpr uint32_t prior = get_compile_time_arg_val(5);
constexpr auto dram = TensorAccessorArgs<6>();
constexpr uint32_t batch = 4;
constexpr uint32_t blocks(uint32_t per_head) {
    return (16 * per_head + cores * batch - 1) / (cores * batch);
}
}

void kernel_main() {
    const uint32_t worker = nx * get_absolute_logical_y() + get_absolute_logical_x();
    const auto k = TensorAccessor(dram, get_common_arg_val<uint32_t>(0), 4096);
    const auto v = TensorAccessor(dram, get_common_arg_val<uint32_t>(1), 4096);
    for (uint32_t j = 0; j < blocks(live); ++j) {
        cb_reserve_back(0, batch);
        const uint32_t dst = get_write_ptr(0);
        for (uint32_t t = 0; t < batch / 2; ++t) {
            uint32_t idx = worker + (j * (batch / 2) + t) * cores;
            if (idx >= 8 * live) idx = 0; // the writer drops the final padding
            const uint32_t src = (idx / live) * src_stride + start + idx % live;
            noc_async_read<4096>(k.get_noc_addr(src), dst + t * 8192, 4096);
            noc_async_read<4096>(v.get_noc_addr(src), dst + t * 8192 + 4096, 4096);
        }
        noc_async_read_barrier();
        cb_push_back(0, batch);
    }
    if constexpr (prior) {
        const auto kh = TensorAccessor(dram, get_common_arg_val<uint32_t>(2), 1088);
        const auto vh = TensorAccessor(dram, get_common_arg_val<uint32_t>(3), 1088);
        const uint32_t origin = get_common_arg_val<uint32_t>(4);
        for (uint32_t j = 0; j < blocks(prior); ++j) {
            cb_reserve_back(1, batch);
            const uint32_t dst = get_write_ptr(1);
            for (uint32_t t = 0; t < batch / 2; ++t) {
                uint32_t idx = worker + (j * (batch / 2) + t) * cores;
                if (idx >= 8 * prior) idx = 0;
                const uint32_t page = origin + (idx % 128) / 8;
                const uint32_t src = ((page < 17 ? page : page - 17) * 8 + idx / 128) * 8 + idx % 8;
                noc_async_read<1088>(kh.get_noc_addr(src), dst + t * 2176, 1088);
                noc_async_read<1088>(vh.get_noc_addr(src), dst + t * 2176 + 1088, 1088);
            }
            noc_async_read_barrier();
            cb_push_back(1, batch);
        }
    }
}
