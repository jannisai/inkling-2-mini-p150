// SPDX-License-Identifier: MIT
// One worker owns a strip of output columns across consecutive packed row blocks.
// Keep the entire BFP8 strip in a single circular buffer, reusing its physical pages
// while the next block selects the same expert.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t kt = get_compile_time_arg_val(0), nt = get_compile_time_arg_val(1);
    constexpr uint32_t strip = get_compile_time_arg_val(2), wave = get_compile_time_arg_val(3);
    constexpr auto aa = TensorAccessorArgs<4>();
    constexpr auto wa = TensorAccessorArgs<aa.next_compile_time_args_offset()>();
    constexpr auto la = TensorAccessorArgs<wa.next_compile_time_args_offset()>();
    const uint32_t asize = get_tile_size(0), wsize = get_tile_size(1);
    const auto a = TensorAccessor(aa,get_arg_val<uint32_t>(0),asize);
    const auto w = TensorAccessor(wa,get_arg_val<uint32_t>(1),wsize);
    const auto labels = TensorAccessor(la,get_arg_val<uint32_t>(2),wave*2);
    constexpr auto ca=TensorAccessorArgs<la.next_compile_time_args_offset()>();
    const auto count_tensor=TensorAccessor(ca,get_arg_val<uint32_t>(6),32);
    const uint32_t band=get_arg_val<uint32_t>(7);
    const uint32_t column = get_arg_val<uint32_t>(5);
    const uint32_t meta = get_write_ptr(3);
    auto* expert = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(meta);
    for(uint32_t page=0;page<GROUPS/wave;++page)
        noc_async_read(labels.get_noc_addr(page),meta+page*wave*2,wave*2);
    noc_async_read(count_tensor.get_noc_addr(0),meta+GROUPS*2,32);
    noc_async_read_barrier(); invalidate_l1_cache();
    const uint32_t active=*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta+GROUPS*2);
    uint32_t cost=active;
    for(uint32_t g=0;g<active;++g) if(g==0 || expert[g]!=expert[g-1]) cost+=PENALTY;
    const uint32_t lower_cost=cost*band/BANDS,upper_cost=cost*(band+1)/BANDS;
    uint32_t first=0,end=0,work=0;
    for(uint32_t g=0;g<active;++g) {
        if(work<lower_cost) first=g+1;
        if(work<upper_cost) end=g+1;
        work+=1+((g==0 || expert[g]!=expert[g-1])?PENALTY:0);
    }
    cb_reserve_back(4,1); cb_reserve_back(5,1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(4))=end-first;
    auto* bounds=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(5));
    bounds[0]=first; bounds[1]=end; bounds[2]=active+(GROUPS-active)*band/BANDS;
    bounds[3]=active+(GROUPS-active)*(band+1)/BANDS;
    cb_push_back(4,1); cb_push_back(5,1);
    uint32_t last_expert=0xffffffffu;
    for(uint32_t group=first;group<end;++group) {
        const uint32_t e=expert[group];
        cb_reserve_back(0,kt);
        const uint32_t act = get_write_ptr(0);
        for (uint32_t k=0;k<kt;++k)
            noc_async_read(a.get_noc_addr(group*kt+k),act+k*asize,asize);
        cb_reserve_back(1,kt*strip);
        if (e != last_expert) {
            const uint32_t weight = get_write_ptr(1);
            for (uint32_t k=0;k<kt;++k) {
                for (uint32_t j=0;j<strip;++j) {
#ifdef FUSED_SWIGLU
                    const uint32_t tile=(e*kt+k)*nt+column+j%(strip/2)+(j/(strip/2))*(nt/2);
#else
                    const uint32_t tile = (e*kt+k)*nt+column+j;
#endif
                    noc_async_read(w.get_noc_addr(tile),weight+(k*strip+j)*wsize,wsize);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(0,kt);
        cb_push_back(1,kt*strip);
        last_expert = e;
    }
}
