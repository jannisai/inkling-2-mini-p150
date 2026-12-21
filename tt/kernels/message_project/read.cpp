// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t rows=get_compile_time_arg_val(0),cols=get_compile_time_arg_val(1);
    constexpr uint32_t wb=get_compile_time_arg_val(2);
    constexpr auto gp=TensorAccessorArgs<3>();
    constexpr auto fp=TensorAccessorArgs<gp.next_compile_time_args_offset()>();
    constexpr auto wp=TensorAccessorArgs<fp.next_compile_time_args_offset()>();
    constexpr auto hp=TensorAccessorArgs<wp.next_compile_time_args_offset()>();
    constexpr auto mp=TensorAccessorArgs<hp.next_compile_time_args_offset()>();
    const auto g=TensorAccessor(gp,get_arg_val<uint32_t>(2),4096);
    const auto f=TensorAccessor(fp,get_arg_val<uint32_t>(3),wb);
    const auto w=TensorAccessor(wp,get_arg_val<uint32_t>(4),wb);
    const auto h=TensorAccessor(hp,get_arg_val<uint32_t>(5),4096);
    const auto m=TensorAccessor(mp,get_arg_val<uint32_t>(6),4096);
    uint32_t previous=cols;
    for(uint32_t t=get_arg_val<uint32_t>(0);t<get_arg_val<uint32_t>(1);++t) {
        const uint32_t col=t/rows,row=t%rows;
        cb_reserve_back(0,2); cb_reserve_back(1,4); cb_reserve_back(3,2);
        if(previous!=col) {
            for(uint32_t k=0;k<2;++k) {
                noc_async_read(f.get_noc_addr(k*cols+col),get_write_ptr(1)+k*2*wb,wb);
                noc_async_read(w.get_noc_addr(k*cols+col),get_write_ptr(1)+(2*k+1)*wb,wb);
            }
            previous=col;
        }
#ifdef SINGLE_ROW_IO
        for(uint32_t face=0;face<=1024;face+=1024) {
            for(uint32_t k=0;k<2;++k)
                noc_async_read(g.get_noc_addr(row*2+k,face),get_write_ptr(0)+k*4096+face,64);
            noc_async_read(h.get_noc_addr(row*cols+col,face),get_write_ptr(3)+face,64);
            noc_async_read(m.get_noc_addr(row*cols+col,face),get_write_ptr(3)+4096+face,64);
#ifdef REQUEST_ROWS
            for (uint32_t r=1; r<REQUEST_ROWS; ++r) {
                const uint32_t arg=7+3*(r-1);
                const auto controller=TensorAccessor(gp,get_arg_val<uint32_t>(arg),4096);
                const auto hidden=TensorAccessor(hp,get_arg_val<uint32_t>(arg+1),4096);
                const auto message=TensorAccessor(mp,get_arg_val<uint32_t>(arg+2),4096);
                const uint32_t lane=face+r*64;
                for (uint32_t k=0; k<2; ++k)
                    noc_async_read(controller.get_noc_addr(k,face),get_write_ptr(0)+k*4096+lane,64);
                noc_async_read(hidden.get_noc_addr(col,face),get_write_ptr(3)+lane,64);
                noc_async_read(message.get_noc_addr(col,face),get_write_ptr(3)+4096+lane,64);
            }
#endif
        }
#else
        for(uint32_t k=0;k<2;++k) noc_async_read(g.get_noc_addr(row*2+k),get_write_ptr(0)+k*4096,4096);
        noc_async_read(h.get_noc_addr(row*cols+col),get_write_ptr(3),4096);
        noc_async_read(m.get_noc_addr(row*cols+col),get_write_ptr(3)+4096,4096);
#endif
        noc_async_read_barrier(); cb_push_back(0,2); cb_push_back(1,4); cb_push_back(3,2);
    }
}
