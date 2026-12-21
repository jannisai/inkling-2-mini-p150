// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto fp = TensorAccessorArgs<0>();
    const auto recurrent = TensorAccessor(fp, get_arg_val<uint32_t>(2), 4096);
    const auto context = TensorAccessor(fp, get_arg_val<uint32_t>(3), 4096);
    const uint32_t t = get_arg_val<uint32_t>(0);
    const uint32_t index = get_arg_val<uint32_t>(1);
    const uint32_t off = index/16 * 2048 + index%16 * 64;
#ifdef LAST_OFFER
    constexpr uint32_t pieces = 1;
#else
    constexpr auto bf = TensorAccessorArgs<fp.next_compile_time_args_offset()>();
    const auto state = TensorAccessor(bf, get_arg_val<uint32_t>(4), 2048);
    constexpr uint32_t pieces = 3;
    cb_reserve_back(1, 1);
    noc_async_read(state.get_noc_addr(t), get_write_ptr(1), 2048);
#endif
    cb_reserve_back(0, 2*pieces);
    // Dest 0 = latent, 1 = candidate, 2 = gate.
    for (uint32_t i=0; i<pieces; ++i) {
        const uint32_t col = t + (2-i)*8;
        for (uint32_t j=0; j<2; ++j) {
            const uint32_t dst = get_write_ptr(0) + i*4096 + j*1024;
            noc_async_read(recurrent.get_noc_addr(col) + j*1024, dst, 64);
            noc_async_read(context.get_noc_addr(col) + j*1024 + off, dst+4096*pieces, 64);
        }
    }
    noc_async_read_barrier();
    cb_push_back(0, 2*pieces);
#ifndef LAST_OFFER
    cb_push_back(1, 1);
#endif
}
