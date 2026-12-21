// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
#ifdef MESSAGE_GATE
    constexpr uint32_t inputs=4;
    constexpr auto ap=TensorAccessorArgs<0>();
#else
    constexpr uint32_t inputs=2;
    constexpr uint32_t rows=get_compile_time_arg_val(0), heads=get_compile_time_arg_val(1);
    constexpr uint32_t dim=get_compile_time_arg_val(2), stride=get_compile_time_arg_val(3);
    constexpr uint32_t offset=get_compile_time_arg_val(4);
    constexpr auto ap=TensorAccessorArgs<5>();
#endif
    constexpr auto bp=TensorAccessorArgs<ap.next_compile_time_args_offset()>();
#ifdef HEAD_STRIPE
    const auto a=TensorAccessor(ap,get_arg_val<uint32_t>(0),2048);
#else
    const auto a=TensorAccessor(ap,get_arg_val<uint32_t>(0),4096);
#endif
#ifdef GATE_BF16
    constexpr uint32_t gate_bytes = 2048;
#else
    constexpr uint32_t gate_bytes = 4096;
#endif
    const auto b=TensorAccessor(bp,get_arg_val<uint32_t>(1),gate_bytes);
#ifdef MESSAGE_GATE
    constexpr auto cp=TensorAccessorArgs<bp.next_compile_time_args_offset()>();
    constexpr auto dp=TensorAccessorArgs<cp.next_compile_time_args_offset()>();
    const auto c=TensorAccessor(cp,get_arg_val<uint32_t>(2),4096);
    const auto d=TensorAccessor(dp,get_arg_val<uint32_t>(3),4096);
#endif
#ifdef HEAD_STRIPE
    const uint32_t end = get_arg_val<uint32_t>(inputs+1);
    for (uint32_t lo=get_arg_val<uint32_t>(inputs); lo<end; lo+=HEAD_STRIPE) {
        cb_reserve_back(0,HEAD_STRIPE);
        cb_reserve_back(1,HEAD_STRIPE);
        for (uint32_t j=0; j<HEAD_STRIPE; ++j) {
            const uint32_t tile=lo+j, row=tile/(heads*dim), col=tile%(heads*dim);
            const uint32_t h=(col/dim*rows+row)*dim+col%dim;
            noc_async_read(a.get_noc_addr(h),get_write_ptr(1)+j*2048,2048);
            noc_async_read(b.get_noc_addr(row*stride+offset+col),get_write_ptr(0)+j*gate_bytes,gate_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(0,HEAD_STRIPE);
        cb_push_back(1,HEAD_STRIPE);
    }
#else
    for(uint32_t tile=get_arg_val<uint32_t>(inputs); tile<get_arg_val<uint32_t>(inputs+1); ++tile) {
        cb_reserve_back(0,inputs);
        const uint32_t addr=get_write_ptr(0);
#ifdef MESSAGE_GATE
        noc_async_read(a.get_noc_addr(tile),addr,4096);
        noc_async_read(b.get_noc_addr(tile),addr+4096,4096);
        noc_async_read(c.get_noc_addr(tile),addr+8192,4096);
        noc_async_read(d.get_noc_addr(tile),addr+12288,4096);
#else
        const uint32_t row=tile/(heads*dim), column=tile%(heads*dim);
        const uint32_t head=column/dim, feature=column%dim;
        noc_async_read(a.get_noc_addr((head*rows+row)*dim+feature),addr,4096);
        noc_async_read(b.get_noc_addr(row*stride+offset+column),addr+4096,4096);
#endif
        noc_async_read_barrier();
        cb_push_back(0,inputs);
    }
#endif
}
