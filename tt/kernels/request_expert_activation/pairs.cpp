// SPDX-License-Identifier: MIT
// Each projection writes only the live even rows of a pair. The SFPU
// operates lane by lane and only those rows take part in the down matmul.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<1>();
    const auto gates = TensorAccessor(args, get_arg_val<uint32_t>(0), 2048);
    const auto begin = get_arg_val<uint32_t>(1), end = get_arg_val<uint32_t>(2);
    for (uint32_t job = begin; job < end; ++job) {
        cb_reserve_back(0, 2);
        const uint32_t dst = get_write_ptr(0);
        const uint32_t tile = (job / 36) * 72 + job % 36;
        noc_async_read(gates.get_noc_addr(tile), dst, 2048);
        noc_async_read(gates.get_noc_addr(tile + 36), dst + 2048, 2048);
        noc_async_read_barrier();
        cb_push_back(0, 2);
    }
}
