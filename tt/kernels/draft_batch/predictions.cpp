// SPDX-License-Identifier: MIT
// Last DSpark layer. Read only the predicted rows of one residual block
// and its matching query heads, directly into the two projection inputs.
#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    constexpr uint32_t count=get_compile_time_arg_val(0);
    constexpr bool folded=get_compile_time_arg_val(1);
    constexpr uint32_t workers=get_compile_time_arg_val(2);
    constexpr auto spec=TensorAccessorArgs<3>();
    constexpr uint32_t bytes=2048, residue=72, attention=96;
    static_assert(count>=1 && count<=7);
    constexpr uint32_t fetch=((count+2)/2)*64;  // aligned pair containing the last retained row
    const uint32_t temp=get_write_ptr(0), input=temp+bytes;
    auto* buf=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(temp);
    for (uint32_t i=get_arg_val<uint32_t>(0); i<residue+attention; i+=workers) {
        const bool query=i>=residue;
        const uint32_t dst_col=query ? i-residue : i;
        const uint32_t head=dst_col/4;
        const uint32_t src_col=(folded && query) ? head/3*4+dst_col%4 : dst_col;
        // The three query heads of a KV head occupy aligned eight-row groups.
        const uint32_t first=(folded && query) ? head%3*8 : 0;
        const uint32_t off=first/16*1024+(first%16)*32;
        const auto src=TensorAccessor(spec,get_arg_val<uint32_t>(query ? 2 : 1),bytes);
        const auto dst=TensorAccessor(spec,get_arg_val<uint32_t>(query ? 4 : 3),bytes);
        for (uint32_t j=0;j<bytes;j+=MEM_ZEROS_SIZE) {
            const uint32_t left=bytes-j;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE),temp+j,left<MEM_ZEROS_SIZE?left:MEM_ZEROS_SIZE);
        }
        const uint64_t at=src.get_noc_addr(src_col,off);
        noc_async_read(at,input,fetch);
        noc_async_read(at+512,input+256,fetch);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t j=0;j<count*8;++j) {
            buf[j]=buf[512+8+j];
            buf[128+j]=buf[512+64+8+j];
        }
        noc_async_write(temp,dst.get_noc_addr(dst_col),bytes);
        noc_async_write_barrier();
    }
}
