// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
#include "../rms_read.hpp"
#ifdef SHARE_PANEL
#include "../shared_panel.hpp"
#endif
void kernel_main() {
    constexpr uint32_t cols=get_compile_time_arg_val(0);
    constexpr auto hp=TensorAccessorArgs<1>();
    constexpr auto mp=TensorAccessorArgs<hp.next_compile_time_args_offset()>();
    constexpr auto wp=TensorAccessorArgs<mp.next_compile_time_args_offset()>();
    const auto h=TensorAccessor(hp,get_arg_val<uint32_t>(2),4096);
    const auto m=TensorAccessor(mp,get_arg_val<uint32_t>(3),4096);
    const auto w=TensorAccessor(wp,get_arg_val<uint32_t>(4),INK_RESIDENT ? 2048 : 4096);
#if INK_RESIDENT
    static_assert(RANK_TILES == 2);
#ifdef WRITER_PANEL
    (void)w;
#elif defined(SHARE_PANEL)
    shared_panel<4*cols,2048>(w, 5);
#else
    cb_reserve_back(1,4*cols);
    const uint32_t resident=get_write_ptr(1);
    for (uint32_t tile=0;tile<4*cols;++tile)
        noc_async_read(w.get_noc_addr(tile), resident+2048*tile, 2048);
    noc_async_read_barrier();
    cb_push_back(1,4*cols);
#endif
#endif
    for(uint32_t job=get_arg_val<uint32_t>(0);job<get_arg_val<uint32_t>(1);++job) {
        const uint32_t row=job/(2/RANK_TILES),rank=(job%(2/RANK_TILES))*RANK_TILES;
        for(uint32_t stream=0;stream<2;++stream) {
            read_rms_row<0,cols>([&](uint32_t k) {
                const uint32_t tile = row * cols + k;
                return stream ? m.get_noc_addr(tile) : h.get_noc_addr(tile);
            });
#if !INK_RESIDENT
        for(uint32_t base=stream*cols;base<(stream+1)*cols;base+=8) {
            cb_reserve_back(1,8*RANK_TILES);
            for(uint32_t j=0;j<8;++j) for(uint32_t k=0;k<RANK_TILES;++k)
                noc_async_read(w.get_noc_addr((base+j)*2+rank+k),get_write_ptr(1)+(j*RANK_TILES+k)*4096,4096);
            noc_async_read_barrier(); cb_push_back(1,8*RANK_TILES);
        }
#endif
        }
    }
}
