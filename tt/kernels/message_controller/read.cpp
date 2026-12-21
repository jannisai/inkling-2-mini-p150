// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t cols=get_compile_time_arg_val(0);
    constexpr auto hp=TensorAccessorArgs<1>();
    constexpr auto mp=TensorAccessorArgs<hp.next_compile_time_args_offset()>();
    constexpr auto wp=TensorAccessorArgs<mp.next_compile_time_args_offset()>();
    const auto h=TensorAccessor(hp,get_arg_val<uint32_t>(2),4096);
    const auto m=TensorAccessor(mp,get_arg_val<uint32_t>(3),4096);
    const auto w=TensorAccessor(wp,get_arg_val<uint32_t>(4),4096);
    for(uint32_t job=get_arg_val<uint32_t>(0);job<get_arg_val<uint32_t>(1);++job) {
        const uint32_t row=job/2,rank=job%2;
        for(uint32_t stream=0;stream<2;++stream) {
            cb_reserve_back(0,cols);
            for(uint32_t k=0;k<cols;++k) {
                const uint32_t tile=row*cols+k;
                noc_async_read(stream?m.get_noc_addr(tile):h.get_noc_addr(tile),get_write_ptr(0)+4096*k,4096);
            }
            noc_async_read_barrier(); cb_push_back(0,cols);
        }
        for(uint32_t base=0;base<2*cols;base+=8) {
            cb_reserve_back(1,8);
            for(uint32_t j=0;j<8;++j) noc_async_read(w.get_noc_addr((base+j)*2+rank),get_write_ptr(1)+j*4096,4096);
            noc_async_read_barrier(); cb_push_back(1,8);
        }
    }
}
