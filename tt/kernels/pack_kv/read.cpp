// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr auto pages_args = TensorAccessorArgs<0>();
constexpr auto pos_args = TensorAccessorArgs<pages_args.next_compile_time_args_offset()>();
constexpr auto key_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
constexpr auto value_args = TensorAccessorArgs<key_args.next_compile_time_args_offset()>();
inline auto words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}
}

void kernel_main() {
    const uint32_t kind = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    cb_reserve_back(3, 1);
    cb_reserve_back(0, 1);
    const uint32_t st = get_write_ptr(3);
    const uint32_t tile = get_write_ptr(0);
    for (uint32_t r = 0; r < rows; ++r) {
        const auto pos = TensorAccessor(pos_args, get_arg_val<uint32_t>(5 + 3*r));
        noc_async_read(pos.get_noc_addr(0), st + 64*r, 4);
    }
    for (uint32_t p = 0; p < 2048; p += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), tile + p, 2048-p < MEM_ZEROS_SIZE ? 2048-p : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t entry = words(st + 64*r)[0] / 64;
        const auto table = TensorAccessor(pages_args, get_arg_val<uint32_t>(6 + 3*r));
        noc_async_read(table.get_noc_addr(0, (entry / 16) * 64), st + 512 + 64*r, 64);
    }
    // A work item is two adjacent KV heads at the same dimension tile.
    // BF16 source and staging rows both start on a 64-byte boundary.
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t src = get_arg_val<uint32_t>(4 + 3*r);
        for (uint32_t j = 0; j < count; ++j) {
            const uint32_t work = first + j;
            const auto v = kind ? TensorAccessor(value_args, src, 2048).get_noc_addr(work / 4)
                                : TensorAccessor(key_args, src, 2048).get_noc_addr(work / 4);
            const uint32_t pair = j * rows + r;
            const uint32_t dst = tile + (pair / 8) * 1024 + (pair % 8) * 64;
            noc_async_read(v + (work % 4) * 64, dst, 64);
            noc_async_read(v + (work % 4) * 64 + 512, dst + 512, 64);
        }
    }
    noc_async_read_barrier();
    cb_push_back(0, 1);
    invalidate_l1_cache();
    cb_reserve_back(2, 1);
    auto info = words(get_write_ptr(2));
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t pos = words(st + 64*r)[0];
        const uint32_t page = words(st + 512 + 64*r)[(pos / 64) % 16];
        info[r] = page * 64 + (pos % 64);
    }
    cb_push_back(2, 1);
}
