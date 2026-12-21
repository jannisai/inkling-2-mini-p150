// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main(){
    constexpr uint32_t kt=get_compile_time_arg_val(0);
    constexpr auto xa=TensorAccessorArgs<1>();
    constexpr auto wa=TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    const uint32_t bytes=get_tile_size(0),col=get_arg_val<uint32_t>(4);
    const auto x=TensorAccessor(xa,get_arg_val<uint32_t>(0),bytes);
    const auto w=TensorAccessor(wa,get_arg_val<uint32_t>(1),4096);
    cb_reserve_back(1,kt*2);const uint32_t wt=get_write_ptr(1);
    for(uint32_t k=0;k<kt;++k) for(uint32_t j=0;j<2;++j)
        noc_async_read(w.get_noc_addr(k*4+col+j),wt+(k*2+j)*4096,4096);
    noc_async_read_barrier();cb_push_back(1,kt*2);
    for(uint32_t r=get_arg_val<uint32_t>(2);r<get_arg_val<uint32_t>(3);++r){
        cb_reserve_back(0,kt);const uint32_t row=get_write_ptr(0);
        for(uint32_t k=0;k<kt;++k) noc_async_read(x.get_noc_addr(r*kt+k),row+k*bytes,bytes);
        noc_async_read_barrier();cb_push_back(0,kt);
    }
}
