// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t requests = get_compile_time_arg_val(0);
    constexpr uint32_t grid_x = get_compile_time_arg_val(1);
    constexpr uint32_t workers = get_compile_time_arg_val(2);
    constexpr auto ka = TensorAccessorArgs<3>();
    constexpr auto va = TensorAccessorArgs<ka.next_compile_time_args_offset()>();
    constexpr auto packed = TensorAccessorArgs<va.next_compile_time_args_offset()>();
    constexpr uint32_t tile = 2048;
    const uint32_t worker = get_absolute_logical_y() * grid_x + get_absolute_logical_x();
    const auto pk = TensorAccessor(packed, get_common_arg_val<uint32_t>(2*requests), tile);
    const auto pv = TensorAccessor(packed, get_common_arg_val<uint32_t>(2*requests+1), tile);
    const uint32_t dst = get_write_ptr(0);
    for (uint32_t i=0; i<2*tile; i+=MEM_ZEROS_SIZE) {
        constexpr uint32_t bytes = 2*tile;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst+i, bytes-i < MEM_ZEROS_SIZE ? bytes-i : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    for (uint32_t col=worker; col<72; col+=workers) {
        for (uint32_t r=0; r<requests; ++r) {
            const uint32_t row = (r%2)*1024 + (r/2)*64;
            const auto k = TensorAccessor(ka, get_common_arg_val<uint32_t>(r), tile);
            const auto v = TensorAccessor(va, get_common_arg_val<uint32_t>(requests+r), tile);
            noc_async_read(k.get_noc_addr(col), dst+row, 64);
            noc_async_read(k.get_noc_addr(col,512), dst+row+512, 64);
            noc_async_read(v.get_noc_addr(col), dst+tile+row, 64);
            noc_async_read(v.get_noc_addr(col,512), dst+tile+row+512, 64);
        }
        noc_async_read_barrier();
        noc_async_write(dst, pk.get_noc_addr(col), tile);
        noc_async_write(dst+tile, pv.get_noc_addr(col), tile);
        noc_async_write_barrier();
    }
}
