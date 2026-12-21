// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
#include "../rms_read.hpp"
#ifdef SHARE_PANEL
#include "../shared_panel.hpp"
#endif
void kernel_main() {
    constexpr uint32_t depth=get_compile_time_arg_val(0), cols=get_compile_time_arg_val(1);
    constexpr auto ap=TensorAccessorArgs<2>();
    constexpr auto qp=TensorAccessorArgs<ap.next_compile_time_args_offset()>();
    const auto query=TensorAccessor(qp,get_arg_val<uint32_t>(2),4096);
#ifdef WRITER_PANEL
    (void)query;
#elif defined(SHARE_PANEL)
#ifdef DEPTH_MIX
    shared_panel<cols,4096>(query, 3+depth+depth-1);
#else
    shared_panel<cols,4096>(query, 3+depth);
#endif
#else
    cb_reserve_back(1,cols);
    for(uint32_t k=0;k<cols;++k) noc_async_read(query.get_noc_addr(k),get_write_ptr(1)+4096*k,4096);
    noc_async_read_barrier(); cb_push_back(1,cols);
#endif
    for(uint32_t row=get_arg_val<uint32_t>(0);row<get_arg_val<uint32_t>(1);++row) {
#ifdef PAST_SCORES
        cb_reserve_back(6,depth-1);
        const uint32_t buf = get_write_ptr(6);
        for (uint32_t d=0; d+1<depth; ++d) {
            const auto score=TensorAccessor(ap,get_arg_val<uint32_t>(4+d),4096);
            noc_async_read(score.get_noc_addr(row),buf+d*4096,4096);
        }
        constexpr uint32_t live = 1;
#else
        constexpr uint32_t live = depth;
#endif
        for(uint32_t d=0;d<live;++d) {
            const auto state=TensorAccessor(ap,get_arg_val<uint32_t>(3+d),4096);
#ifdef LIVE_UNIT
            constexpr uint32_t raw = 7;
#else
            constexpr uint32_t raw = 0;
#endif
            read_rms_row<raw,cols>([&](uint32_t k) { return state.get_noc_addr(row*cols+k); });
#ifdef PAST_SCORES
            cb_push_back(6,depth-1);
#ifdef DEPTH_MIX
            // Stream only completed blocks. The normalization result is
            // still in local SRAM when the mixer reaches the final block.
            constexpr uint32_t nt = DEPTH_STRIPE;
#ifdef NARROW_HISTORY
            constexpr uint32_t page = 2048;
#else
            constexpr uint32_t page = 4096;
#endif
            static_assert(cols % nt == 0);
            for (uint32_t col=0; col<cols; col+=nt) {
                cb_reserve_back(8,nt*(depth-1));
                const uint32_t history = get_write_ptr(8);
                for (uint32_t k=0; k+1<depth; ++k) {
                    const auto prior=TensorAccessor(ap,get_arg_val<uint32_t>(3+depth+k),page);
                    for (uint32_t j=0; j<nt; ++j)
                        noc_async_read(prior.get_noc_addr(row*cols+col+j),history+(k*nt+j)*page,page);
                }
                noc_async_read_barrier();
                cb_push_back(8,nt*(depth-1));
            }
#endif
#endif
        }
    }
}
