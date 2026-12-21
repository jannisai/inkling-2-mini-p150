// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t head_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t gate_offset = get_compile_time_arg_val(1);
    constexpr auto ha = TensorAccessorArgs<2>();
    constexpr auto ga = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    const auto heads = TensorAccessor(ha, get_arg_val<uint32_t>(0), 2048);
    const auto gate = TensorAccessor(ga, get_arg_val<uint32_t>(1), 4096);
    const uint32_t begin = get_arg_val<uint32_t>(2), end = get_arg_val<uint32_t>(3);
    for (uint32_t col = begin; col < end; ++col) {
        cb_reserve_back(0, 2);
        const uint32_t addr = get_write_ptr(0);
        const uint32_t head = col / head_tiles;
        const uint32_t tile = col % head_tiles;
        const uint32_t row_offset = (head / 16) * 1024 + ((head % 16) / 2) * 64;
        for (uint32_t face = 0; face < 2; ++face) {
            noc_async_read(heads.get_noc_addr(tile, row_offset + face*512), addr + 128 + face*64, 64);
            noc_async_read(gate.get_noc_addr(gate_offset + col, face*1024), addr + 4096 + face*1024, 64);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        // Read complete aligned pairs of BF16 rows, then expand just this head's row.
        for (uint32_t face = 0; face < 2; ++face) {
            auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr + face*1024);
            auto* pair = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr + 128 + face*64);
            for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t packed = pair[(head%2)*8+j];
                words[2*j+1] = packed & 0xffff0000u;
                words[2*j] = packed << 16;
            }
        }
        cb_push_back(0, 2);
    }
}
