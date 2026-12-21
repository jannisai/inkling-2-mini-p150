// SPDX-License-Identifier: MIT
//
// kv_tiles writer: every merged tile back to its place in the cache. See kv_tiles.py. Original to this repository.
//
// Compile-time args: 0 bytes of a K tile, 1 bytes of a V tile, then TensorAccessorArgs of a K and of a V cache
// Runtime args:      0 kind (0 K, 1 V), 1 cache address

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t CB_OUT_K = 4, CB_OUT_V = 5, CB_WINFO = 7, CB_ADDR = 8;
constexpr uint32_t K_BYTES = get_compile_time_arg_val(0);
constexpr uint32_t V_BYTES = get_compile_time_arg_val(1);
constexpr auto k_args = TensorAccessorArgs<2>();
constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();

typedef uint32_t __attribute__((may_alias)) word_t;
inline volatile tt_l1_ptr word_t* words(uint32_t address) {
    return reinterpret_cast<volatile tt_l1_ptr word_t*>(address);
}
}  // namespace

void kernel_main() {
    const uint32_t kind = get_arg_val<uint32_t>(0);
    const uint32_t tile_bytes = kind ? V_BYTES : K_BYTES;
    const uint32_t cb_out = kind ? CB_OUT_V : CB_OUT_K;
    const auto k_cache = TensorAccessor(k_args, get_arg_val<uint32_t>(1), K_BYTES);
    const auto v_cache = TensorAccessor(v_args, get_arg_val<uint32_t>(1), V_BYTES);
    cb_wait_front(CB_WINFO, 1);
    const uint32_t tiles = words(get_read_ptr(CB_WINFO))[0];
    cb_pop_front(CB_WINFO, 1);
    for (uint32_t t = 0; t < tiles; ++t) {
        cb_wait_front(cb_out, 1);
        cb_wait_front(CB_ADDR, 1);
        const uint32_t tile = words(get_read_ptr(CB_ADDR))[0];
        noc_async_write(get_read_ptr(cb_out), kind ? v_cache.get_noc_addr(tile) : k_cache.get_noc_addr(tile),
                        tile_bytes);
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
        cb_pop_front(CB_ADDR, 1);
    }
}
