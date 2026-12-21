// SPDX-License-Identifier: MIT
// Counts are private to each contiguous token range. Ranges communicate only
// through the completed table between this launch and the prefix calculation.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t rows=get_compile_time_arg_val(0);
    constexpr auto ip=TensorAccessorArgs<1>();
    constexpr auto hp=TensorAccessorArgs<ip.next_compile_time_args_offset()>();
    const auto ids=TensorAccessor(ip,get_arg_val<uint32_t>(0),256);
    const auto histogram=TensorAccessor(hp,get_arg_val<uint32_t>(1),512);
    const uint32_t task=get_arg_val<uint32_t>(2), local=get_write_ptr(0), counts=get_write_ptr(1);
    for(uint32_t j=0;j<rows/8;++j) noc_async_read(ids.get_noc_addr(task*rows/8+j),local+j*256,256);
    noc_async_read_barrier(); invalidate_l1_cache();
    const auto* entries=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(local);
    auto* hist=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts);
    for(uint32_t e=0;e<128;++e) hist[e]=0;
    for(uint32_t j=0;j<8*rows;++j) ++hist[entries[j]];
    noc_async_write(counts,histogram.get_noc_addr(task),512);
    noc_async_write_barrier();
}
