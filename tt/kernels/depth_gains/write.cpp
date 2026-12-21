// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
#ifdef WRITER_PANEL
#include "../shared_panel.hpp"
#endif
void kernel_main() {
    constexpr uint32_t depth=get_compile_time_arg_val(0), rows=get_compile_time_arg_val(1);
    constexpr auto p=TensorAccessorArgs<2>();
#ifdef WRITER_PANEL
    constexpr auto next=p.next_compile_time_args_offset();
    constexpr uint32_t n=get_compile_time_arg_val(next);
    constexpr uint32_t first=get_compile_time_arg_val(next+1);
    constexpr auto qp=TensorAccessorArgs<next+2>();
    const auto w=TensorAccessor(qp,get_arg_val<uint32_t>(first),4096);
    shared_panel<n,4096>(w,first+1);
#endif
#ifdef DEPTH_MIX
    constexpr uint32_t nq=DEPTH_MIX;
    constexpr uint32_t nt=DEPTH_STRIPE;
    constexpr uint32_t cols=72;
    const uint32_t offset=get_arg_val<uint32_t>(2);
    // Cleared once, then reused without changing any padding lanes.
    const uint32_t gains=get_write_ptr(9);
    for(uint32_t j=0; j<depth*nq*4096; j+=MEM_ZEROS_SIZE)
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE),gains+j,MEM_ZEROS_SIZE);
    noc_async_read_barrier();
    for(uint32_t row=get_arg_val<uint32_t>(0);row<get_arg_val<uint32_t>(1);++row) {
        cb_wait_front(2,depth);
        cb_reserve_back(9,depth*nq);
        invalidate_l1_cache();
        auto* panel=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gains);
        const auto* probs=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(2));
        for(uint32_t q=0; q<nq; ++q) for(uint32_t k=0; k<depth; ++k) {
            for(uint32_t r=0; r<32; ++r) {
                const uint32_t at = r/16*512+r%16*16;
#ifdef DEPTH_FOLD
                // The first tile carries three gains per token. The second
                // supplies up to two more when the depth exceeds three.
                const uint32_t stripe = k % 3;
                const uint32_t pos = (k / 3) * 1024 + at + (stripe / 2) * 256 + (stripe % 2);
                const uint32_t gain = probs[k*1024+at+offset];
#pragma GCC unroll 8
                for (uint32_t i = 0; i < 8; ++i) panel[pos + i*2] = gain;
#else
                panel[(q*depth+k)*1024+at] = probs[k*1024+at+offset+q];
#endif
            }
        }
        cb_pop_front(2,depth);
        cb_push_back(9,depth*nq);
        for(uint32_t col=0; col<cols; col+=nt) {
            cb_wait_front(10,nt*nq);
            const uint32_t src=get_read_ptr(10);
            for(uint32_t q=0; q<nq; ++q) {
                const auto out=TensorAccessor(p,get_arg_val<uint32_t>(3+q),4096);
                for(uint32_t j=0; j<nt; ++j)
                    noc_async_write(src+(q*nt+j)*4096,out.get_noc_addr(row*cols+col+j),4096);
            }
            noc_async_write_barrier();
            cb_pop_front(10,nt*nq);
        }
    }
#else
    const auto out=TensorAccessor(p,get_arg_val<uint32_t>(2),4096);
    for(uint32_t row=get_arg_val<uint32_t>(0);row<get_arg_val<uint32_t>(1);++row) {
        cb_wait_front(2,depth);
        for(uint32_t d=0;d<depth;++d) noc_async_write(get_read_ptr(2)+d*4096,out.get_noc_addr(d*rows+row),4096);
#ifdef LIVE_UNIT
        // The scores are the last user of the normalized state on compute.
        // It is safe to release that state once both outputs are in DRAM.
        const auto unit=TensorAccessor(p,get_arg_val<uint32_t>(3),4096);
        constexpr uint32_t cols=72;
        cb_wait_front(0,cols);
        for(uint32_t k=0;k<cols;++k) noc_async_write(get_read_ptr(0)+k*4096,unit.get_noc_addr(row*cols+k),4096);
#endif
        noc_async_write_barrier(); cb_pop_front(2,depth);
#ifdef LIVE_UNIT
        cb_pop_front(0,cols);
#endif
    }
#endif
}
