// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

namespace {
// The first 16 scores for one state occupy one contiguous 64-byte face row.
// States 16..31 use the bottom-left face at byte 2048. Reduction is elementwise.
inline void send_scores(uint32_t source, uint64_t dest) {
#ifdef BANK_SCORE_DEPTH
    constexpr uint32_t depth = BANK_SCORE_DEPTH;
    static_assert(depth >= 1 && depth <= 32);
    constexpr uint32_t first_rows = depth < 16 ? depth : 16;
    noc_async_write(source, dest, first_rows * 64);
    if constexpr (depth > 16)
        noc_async_write(source + 2048, dest + 2048, (depth - 16) * 64);
#else
    noc_async_write(source, dest, 4096);
#endif
}
}

void kernel_main(){
    constexpr uint32_t nq=get_compile_time_arg_val(0),span=get_compile_time_arg_val(1),shards=get_compile_time_arg_val(2);
    constexpr auto oa=TensorAccessorArgs<3>();
    const uint32_t rank=get_arg_val<uint32_t>(0);
    const uint32_t lx=get_arg_val<uint32_t>(1),ly=get_arg_val<uint32_t>(2);
    cb_wait_front(9,1);
    const auto partial_dst = get_noc_addr(lx, ly, get_write_ptr(10) + 4096*rank);
#ifdef BANK_PARTIAL_SPAN
    send_scores(get_read_ptr(9), partial_dst);
#else
    noc_async_write(get_read_ptr(9), partial_dst, 4096);
#endif
    noc_async_write_barrier();
    cb_pop_front(9,1);
    noc_semaphore_inc(get_noc_addr(lx,ly,get_semaphore(0)),1);
    noc_async_atomic_barrier();
    if(rank==0){
        cb_reserve_back(10,shards);
        auto* done=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        noc_semaphore_wait(done,shards);
        noc_semaphore_set(done,0);
        cb_push_back(10,shards);
        cb_wait_front(11,1);
        for(uint32_t s=0;s<shards;++s)
            send_scores(get_read_ptr(11),get_noc_addr(get_arg_val<uint32_t>(1+2*s),get_arg_val<uint32_t>(2+2*s),get_write_ptr(12)));
        noc_async_write_barrier();
        for(uint32_t s=0;s<shards;++s)
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(1+2*s),get_arg_val<uint32_t>(2+2*s),get_semaphore(1)),1);
        noc_async_atomic_barrier();
        cb_pop_front(11,1);
    }
#ifdef BANK_QUERY_TILE
    // Only the first logical row of each output is live. Keep output
    // addresses compatible with the per-query consumer.
    cb_wait_front(2,span);
    for(uint32_t q=0;q<nq;++q){
        const auto out=TensorAccessor(oa,get_arg_val<uint32_t>(1+2*shards+q),4096);
        for(uint32_t j=0;j<span;++j){
            const uint32_t src=get_read_ptr(2)+4096*j+64*q;
            const auto dst=out.get_noc_addr(rank*span+j);
            noc_async_write(src,dst,64);
            noc_async_write(src+1024,dst+1024,64);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(2,span);
#else
    for(uint32_t q=0;q<nq;++q){
        const auto out=TensorAccessor(oa,get_arg_val<uint32_t>(1+2*shards+q),4096);
        cb_wait_front(2,span);
        for(uint32_t j=0;j<span;++j)
            noc_async_write(get_read_ptr(2)+4096*j,out.get_noc_addr(rank*span+j),4096);
        noc_async_write_barrier();
        cb_pop_front(2,span);
    }
#endif
}
