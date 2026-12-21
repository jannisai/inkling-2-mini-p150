// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main(){
    constexpr uint32_t depth=get_compile_time_arg_val(0),nq=get_compile_time_arg_val(1),span=get_compile_time_arg_val(2);
    constexpr auto qa=TensorAccessorArgs<3>();
    constexpr auto sa=TensorAccessorArgs<qa.next_compile_time_args_offset()>();
    const auto query=TensorAccessor(qa,get_arg_val<uint32_t>(1),4096);
    const uint32_t rank=get_arg_val<uint32_t>(0);
    cb_reserve_back(1,span);
    cb_reserve_back(8,span);
    for(uint32_t j=0;j<span;++j){
        const uint32_t dst=get_write_ptr(1)+j*4096;
        for(uint32_t offset=0;offset<4096;offset+=MEM_ZEROS_SIZE)
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE),dst+offset,MEM_ZEROS_SIZE<4096-offset?MEM_ZEROS_SIZE:4096-offset);
        noc_async_read(query.get_noc_addr(rank*span+j),get_write_ptr(8)+j*4096,4096);
    }
    noc_async_read_barrier();
    for(uint32_t k=0;k<depth;++k){
        const auto state=TensorAccessor(sa,get_arg_val<uint32_t>(2+k),4096);
        const uint32_t row=(k/16)*2048+(k%16)*64;
        for(uint32_t j=0;j<span;++j){
            const uint32_t dst=get_write_ptr(1)+4096*j+row;
            noc_async_read(state.get_noc_addr(rank*span+j),dst,64);
            noc_async_read(state.get_noc_addr(rank*span+j,1024),dst+1024,64);
        }
    }
    noc_async_read_barrier();
    cb_push_back(1,span);
    cb_push_back(8,span);
#ifdef BANK_PREFILL_MASK
    // CB0 has one tile. The compute kernel only reads it, so its padding can
    // be initialized once while the score reduction is in flight.
    cb_reserve_back(0,1);
    auto* mask=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(0));
    for(uint32_t i=0;i<1024;++i)mask[i]=0xf149f2cau;
#endif
    auto* ready=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    noc_semaphore_wait(ready,1);
    noc_semaphore_set(ready,0);
    invalidate_l1_cache();
    const auto* logits=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(12));
#ifdef BANK_QUERY_TILE
#ifndef BANK_PREFILL_MASK
    cb_reserve_back(0,1);
#endif
    auto* tile=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(0));
#ifndef BANK_PREFILL_MASK
    for(uint32_t i=0;i<1024;++i)tile[i]=0xf149f2cau;
#endif
    // Row q holds the scores for query q, columns 0 through depth-1.
    for(uint32_t k=0;k<depth;++k)
        for(uint32_t q=0;q<nq;++q)
            tile[(k/16)*256+q*16+k%16]=logits[(k/16)*512+(k%16)*16+q];
    cb_push_back(0,1);
#else
    for(uint32_t q=0;q<nq;++q){
#ifdef BANK_PREFILL_MASK
        if(q!=0)cb_reserve_back(0,1);
#else
        cb_reserve_back(0,1);
#endif
        auto* tile=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(0));
#ifndef BANK_PREFILL_MASK
        for(uint32_t i=0;i<1024;++i)tile[i]=0xf149f2cau;
#endif
        for(uint32_t k=0;k<depth;++k)
            tile[(k/16)*256+k%16]=logits[(k/16)*512+(k%16)*16+q];
        cb_push_back(0,1);
    }
#endif
}
