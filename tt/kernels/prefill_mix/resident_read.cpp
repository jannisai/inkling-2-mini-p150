// SPDX-License-Identifier: MIT
// A probability applies to all feature columns of the same token. Expand it
// only once for each tile row and share state tiles across all output queries.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t depth=get_compile_time_arg_val(0), nq=get_compile_time_arg_val(1);
    constexpr uint32_t rt=get_compile_time_arg_val(2), cols=get_compile_time_arg_val(3);
    constexpr auto layout=TensorAccessorArgs<4>();
    const auto gains=TensorAccessor(layout,get_arg_val<uint32_t>(0),4096);
    const uint32_t begin=get_arg_val<uint32_t>(1),end=get_arg_val<uint32_t>(2),scratch=get_write_ptr(3);
#if INK_COL_MIX && !INK_QUERY_PANEL
    // Only column zero is meaningful. Stale NaNs elsewhere in a reused
    // L1 tile can reach the SFPU broadcast. The gain ring is exactly one
    // panel and stays read-only outside column zero for this entire run.
    const uint32_t base = get_write_ptr(1);
    constexpr uint32_t bytes = depth*nq*4096;
    for (uint32_t j=0; j<bytes; j+=MEM_ZEROS_SIZE) {
        const uint32_t left=bytes-j;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE),base+j,left<MEM_ZEROS_SIZE?left:MEM_ZEROS_SIZE);
    }
    // The first gains read below supplies the barrier.
#endif
    constexpr uint32_t coeff=INK_QUERY_PANEL ? depth : nq*depth;
    uint32_t previous=rt;
    for(uint32_t t=begin;t<end;++t) {
        const uint32_t row=t/cols;
        if(row!=previous) {
            for(uint32_t k=0;k<depth;++k) noc_async_read(gains.get_noc_addr(k*rt+row),scratch+k*4096,4096);
            noc_async_read_barrier(); invalidate_l1_cache();
            cb_reserve_back(1,coeff);
            auto* expanded=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(1));
            const auto* original=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
            for(uint32_t q=0;q<nq;++q) for(uint32_t k=0;k<depth;++k) {
                auto* block=expanded+(INK_QUERY_PANEL ? k : q*depth+k)*1024;
                for(uint32_t r=0;r<32;++r) {
                    const uint32_t base=(r/16)*512+(r%16)*16;
                    const uint32_t v=original[k*1024+base+get_arg_val<uint32_t>(3+depth)+q];
#if INK_QUERY_PANEL
                    // Store each of up to four gains in the even or odd columns of one face.
                    const uint32_t slot=(q/2)*256+(q%2);
                    #pragma GCC unroll 8
                    for (uint32_t c=0; c<8; ++c) block[base+slot+2*c]=v;
#elif INK_COL_MIX
                    block[base]=v;
#else
                    for(uint32_t c=0;c<16;++c) { block[base+c]=v; block[base+256+c]=v; }
#endif
                }
            }
            cb_push_back(1,coeff); previous=row;
        }
        cb_reserve_back(0,depth);
        const uint32_t dst=get_write_ptr(0);
        for(uint32_t k=0;k<depth;++k) {
            const auto state=TensorAccessor(layout,get_arg_val<uint32_t>(3+k),4096);
            noc_async_read(state.get_noc_addr(t),dst+k*4096,4096);
        }
        noc_async_read_barrier(); cb_push_back(0,depth);
    }
}
