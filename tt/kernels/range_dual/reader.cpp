// SPDX-License-Identifier: MIT
// One worker owns a strip of output columns across consecutive packed row blocks.
// Keep the entire BFP8 strip in a single circular buffer, reusing its physical pages
// while the next block selects the same expert.
#include "api/dataflow/dataflow_api.h"
#include "activation_order.hpp"
#ifndef INK_PREFETCH
#define INK_PREFETCH 0
#endif
#if INK_PREFETCH
// INKLING_EXPERT_PREFETCH (range_dual.py): two weight slots. A run's weights are read under their own transaction
// id while the activation reads use another, so a block's rows can be waited for without waiting for the next
// run's weights. The NIU counts a transaction id's outstanding requests in eight bits: stay below half of it, as
// tt-metal's own reads with a transaction id do.
constexpr uint32_t ACT_TRID = 1;
#ifdef OUTPUT_SIDE
constexpr uint32_t WEIGHT_TRID = 3;
#else
constexpr uint32_t WEIGHT_TRID = 2;
#endif
inline void trid_room(uint32_t trid) {
    while (noc_available_transactions(noc_index, trid) < 128) {}
}
#define ACT_READS() noc_async_read_set_trid(ACT_TRID)
#define ACT_BARRIER() noc_async_read_barrier_with_trid(ACT_TRID)
#else
#define ACT_READS() ((void)0)
#define ACT_BARRIER() noc_async_read_barrier()
#endif
template<class Accessor>
static inline void write_row(const Accessor& out,uint32_t row,uint32_t column,uint32_t cols,
                             uint32_t source,uint32_t bytes) {
#if INK_RAW_PAGES
    uint32_t pos=row*cols*64+column*64;
    while(bytes){
        const uint32_t off=pos%2048, n=bytes<2048-off ? bytes:2048-off;
        noc_async_write(source,out.get_noc_addr(pos/2048,off),n);
        pos+=n;source+=n;bytes-=n;
    }
#else
    noc_async_write(source,out.get_noc_addr(row,column*64),bytes);
#endif
}
void kernel_main() {
    constexpr uint32_t kt = get_compile_time_arg_val(0), nt = get_compile_time_arg_val(1);
    constexpr uint32_t strip = get_compile_time_arg_val(2), wave = get_compile_time_arg_val(3);
    constexpr auto aa = TensorAccessorArgs<4>();
    constexpr auto wa = TensorAccessorArgs<aa.next_compile_time_args_offset()>();
    constexpr auto la = TensorAccessorArgs<wa.next_compile_time_args_offset()>();
    constexpr auto ca=TensorAccessorArgs<la.next_compile_time_args_offset()>();
    const auto count_tensor=TensorAccessor(ca,get_arg_val<uint32_t>(6),32);
    const uint32_t band=get_arg_val<uint32_t>(7);
    constexpr uint32_t half=kt/2;
#ifdef OUTPUT_SIDE
    constexpr uint32_t offset=half, weights_cb=5, metadata_cb=6;
    constexpr auto oa=TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const uint32_t osize=get_tile_size(2);
    const auto out=TensorAccessor(oa,get_arg_val<uint32_t>(8),INK_RAW_PAGES ? 2048 : (INK_DOWN_ROW ? nt*64 : osize));
#ifdef INK_STRIPE_ROWS
    constexpr auto fa=TensorAccessorArgs<oa.next_compile_time_args_offset()>();
    const auto fast=TensorAccessor(fa,get_arg_val<uint32_t>(9),nt*64);
    const auto emit=[&](uint32_t row,uint32_t col,uint32_t src) {
        const uint32_t local=row/INK_STRIPE_ROWS;
        if (row%INK_STRIPE_ROWS==0) write_row(fast,local,col,nt,src,strip*64);
#ifdef INK_DOWN_SPAN
        else {
            const uint32_t flat = row-local-1;
            const uint32_t index = flat / INK_DOWN_SPAN;
            const auto part = TensorAccessor(oa,get_arg_val<uint32_t>(index ? index+9 : 8), nt*64);
            write_row(part, flat - index*INK_DOWN_SPAN, col, nt, src, strip*64);
        }
#else
        else write_row(out,row-local-1,col,nt,src,strip*64);
#endif
    };
#endif
#else
    constexpr uint32_t offset=0, weights_cb=1, metadata_cb=3;
#endif
    const uint32_t asize = get_tile_size(0), wsize = get_tile_size(1);
    const auto a = TensorAccessor(aa,get_arg_val<uint32_t>(0),INK_STREAM_INPUT ? kt*64 : asize);
#if INK_STREAM_INPUT && !defined(OUTPUT_SIDE)
    constexpr auto ia = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const auto inverse = TensorAccessor(ia,get_arg_val<uint32_t>(8),128);
    const uint32_t id_address=get_write_ptr(10), zero=get_write_ptr(11);
    for (uint32_t j=0;j<kt*16;++j) reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero)[j]=0;
#endif
    const auto w = TensorAccessor(wa,get_arg_val<uint32_t>(1),wsize);
    const auto labels = TensorAccessor(la,get_arg_val<uint32_t>(2),wave*2);

    const uint32_t column = get_arg_val<uint32_t>(5);
    const uint32_t meta = get_write_ptr(metadata_cb);
    auto* expert = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(meta);
    for(uint32_t page=0;page<GROUPS/wave;++page)
        noc_async_read(labels.get_noc_addr(page),meta+page*wave*2,wave*2);
    noc_async_read(count_tensor.get_noc_addr(0),meta+GROUPS*2,32);
    noc_async_read_barrier(); invalidate_l1_cache();
    const uint32_t active=*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta+GROUPS*2);
#if PENALTY == 0 && defined(FUSED_SWIGLU)
    // Partition the live blocks evenly without walking the labels.
    const uint32_t first=active*band/BANDS, end=active*(band+1)/BANDS;
#else
    uint32_t cost=active;
    for(uint32_t g=0;g<active;++g) if(g==0 || expert[g]!=expert[g-1]) cost+=PENALTY;
    const uint32_t lower_cost=cost*band/BANDS,upper_cost=cost*(band+1)/BANDS;
    uint32_t first=0,end=0,work=0;
    for(uint32_t g=0;g<active;++g) {
        if(work<lower_cost) first=g+1;
        if(work<upper_cost) end=g+1;
        work+=1+((g==0 || expert[g]!=expert[g-1])?PENALTY:0);
    }
#endif
#ifndef OUTPUT_SIDE
    cb_reserve_back(COUNT_CB,1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(COUNT_CB))=end-first;
    cb_push_back(COUNT_CB,1);
#endif
#ifdef OUTPUT_SIDE
    const auto feature = [&](uint32_t j) {
#ifdef INK_BANK_PAIRS
        return column/9 + j*4;
#else
        return column + j;
#endif
    };
#endif
#if defined(OUTPUT_SIDE) && INK_GATE_EARLY == 2
    // One slot of weights. The final consumer of block g's weights is
    // its matmul, so issue g+1 before waiting for g's SwiGLU output.
    const auto drain = [&](uint32_t g) {
        constexpr uint32_t width=strip/2;
        cb_wait_front(2,width);
        const uint32_t src=get_read_ptr(2);
        for (uint32_t j=0; j<width; ++j)
            noc_async_write(src+j*osize, out.get_noc_addr(g*(nt/2)+feature(j)),osize);
        noc_async_write_barrier();
        cb_pop_front(2,width);
    };
#endif
    uint32_t last_expert=0xffffffffu;
#if INK_PREFETCH
#ifndef OUTPUT_SIDE
    cb_reserve_back(12,1);
    {
        auto* starts=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(12));
        for(uint32_t g=first;g<end;++g) starts[g-first]=(g==first || expert[g]!=expert[g-1]) ? 1u : 0u;
    }
    cb_push_back(12,1);
#endif
    // This core's half of K of expert e's strip, into the slot at the write pointer, under WEIGHT_TRID.
    auto issue=[&](uint32_t e) {
        cb_reserve_back(weights_cb,half*strip);
        const uint32_t weight=get_write_ptr(weights_cb);
        noc_async_read_set_trid(WEIGHT_TRID);
        for (uint32_t k=offset;k<offset+half;++k) {
            for (uint32_t j=0;j<strip;++j) {
#ifdef FUSED_SWIGLU
                const uint32_t tile=(e*kt+k)*nt+column+j%(strip/2)+(j/(strip/2))*(nt/2);
#else
                const uint32_t tile = (e*kt+k)*nt+column+j;
#endif
#ifdef BURST_WEIGHT
                const uint32_t c=tile%nt;
                const uint32_t page=e*kt*nt+(c/24*kt+k)*24+c%24;
#else
                const uint32_t page=tile;
#endif
                trid_room(WEIGHT_TRID);
                noc_async_read(w.get_noc_addr(page),weight+((k-offset)*strip+j)*wsize,wsize);
            }
        }
    };
    if(first<end) issue(expert[first]);
#endif
    for(uint32_t group=first;group<end;++group) {
        const uint32_t e=expert[group];
#if INK_SHARE_ROWS && !defined(OUTPUT_SIDE)
        constexpr uint32_t share_arg=8+INK_STREAM_INPUT;
        const uint32_t lane=get_arg_val<uint32_t>(share_arg);
#endif
#ifndef OUTPUT_SIDE
#if INK_STREAM_INPUT
        cb_reserve_back(9,kt);
        const uint32_t act=get_write_ptr(9);
        ACT_READS();
#if INK_SHARE_ROWS
        if(lane==0) {
#endif
        noc_async_read(inverse.get_noc_addr(group),id_address,128);
#if INK_PREFETCH
        // Drain the read command register before polling the transaction's
        // outstanding count. An isolated 128-byte request can otherwise
        // look complete before it has even entered the NoC. Selecting the
        // same tag waits for the command buffer and keeps later row reads
        // independent of the prefetched weights.
        noc_async_read_set_trid(ACT_TRID);
#endif
        ACT_BARRIER(); invalidate_l1_cache();
        for (uint32_t r=0;r<32;++r) {
            const uint32_t token=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(id_address)[r];
            const auto address=token==INK_INPUT_TOKENS ? get_noc_addr(zero) : a.get_noc_addr(token);
            noc_async_read(address,act+r*kt*64,kt*64);
        }
#if INK_SHARE_ROWS
        }
#endif
#else
        cb_reserve_back(0,kt);
        const uint32_t act = get_write_ptr(0);
        ACT_READS();
#if INK_SHARE_ROWS
        if(lane==0)
#endif
        {
#if INK_BANK_READ
            static_assert(NUM_DRAM_BANKS==8, "P150 interleaved DRAM layout required");
            for (uint32_t lane=0;lane<8;++lane) {
                const uint32_t tiles=(kt+7-lane)/8;
                noc_async_read(a.get_noc_addr(group*kt+lane),
                               act+ink_activation_tile<kt>(lane)*asize,tiles*asize);
            }
#else
            for (uint32_t k=0;k<kt;++k)
                noc_async_read(a.get_noc_addr(group*kt+k),act+k*asize,asize);
#endif
        }
#endif
#endif
#ifdef INK_GATE_SPAN
#ifndef OUTPUT_SIDE
        // Let the four strips start tilizing the input independently
        // of the DRAM bank pair that supplies each worker's weights.
        ACT_BARRIER();
#endif
#elif INK_PREFETCH
#ifndef OUTPUT_SIDE
        ACT_BARRIER();                       // the block's rows (lane 0's, which the peers read below)
#endif
#else
        cb_reserve_back(weights_cb,half*strip);
        if (e != last_expert) {
            const uint32_t weight = get_write_ptr(weights_cb);
#ifdef INK_BANK_PAIRS
            // The decode layout is [expert, group of 24, K, 3, bank].
            // A run of K rows on a single bank is contiguous in DRAM.
            // Keep that order in SRAM. Worker b covers gate features
            // 4*j+b and their matched up columns 4*j+b+36.
            static_assert(nt == 72 && kt == 72 && strip == 18 && NUM_DRAM_BANKS == 8);
            const uint32_t b = column / 9;
            // Six BFP4 tiles per request (two K steps). Unbounded
            // 62,208-byte bursts stalled under repeated P150 replay.
            constexpr uint32_t chunk = 6 * 576;
            for (uint32_t off=0;off<half*3*wsize;off+=chunk) for (uint32_t j=0; j<6; ++j) {
                // Reverse which bank issues first on alternate expert bands.
                const uint32_t item = j/2 + ((j+band)&1)*3;
                const uint32_t bank = b + (item / 3) * 4;
                const uint32_t page = ((e*3 + item%3) * kt + offset) * 24 + bank;
                noc_async_read<chunk>(w.get_noc_addr(page)+off, weight+item*half*3*wsize+off, chunk);
            }
#else
            for (uint32_t k=offset;k<offset+half;++k) {
                for (uint32_t j=0;j<strip;++j) {
#ifdef FUSED_SWIGLU
                    const uint32_t tile=(e*kt+k)*nt+column+j%(strip/2)+(j/(strip/2))*(nt/2);
#else
                    const uint32_t tile = (e*kt+k)*nt+column+j;
#endif
#ifdef BURST_WEIGHT
                    const uint32_t c=tile%nt;
                    const uint32_t page=e*kt*nt+(c/24*kt+k)*24+c%24;
#else
                    const uint32_t page=tile;
#endif
                    noc_async_read(w.get_noc_addr(page),weight+((k-offset)*strip+j)*wsize,wsize);
                }
            }
#endif
        }
#if defined(OUTPUT_SIDE) && INK_GATE_EARLY == 2
        if (group > first) drain(group-1);
#endif
        noc_async_read_barrier();
        cb_push_back(weights_cb,half*strip);
#endif
#ifndef OUTPUT_SIDE
#if INK_SHARE_ROWS
        const uint32_t ready_addr=get_semaphore(0), ack_addr=get_semaphore(1);
        auto* ready=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        auto* ack=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ack_addr);
        if(lane==0){
            for(uint32_t peer=1;peer<INK_SHARE_ROWS;++peer){
                const uint32_t px=get_arg_val<uint32_t>(share_arg+1+2*peer),py=get_arg_val<uint32_t>(share_arg+2+2*peer);
                noc_semaphore_inc(get_noc_addr(px,py,ready_addr),1);
            }
            noc_semaphore_wait(ack,INK_SHARE_ROWS-1);
            noc_semaphore_set(ack,0);
        }else{
            const uint32_t sx=get_arg_val<uint32_t>(share_arg+1),sy=get_arg_val<uint32_t>(share_arg+2);
            noc_semaphore_wait(ready,1);noc_semaphore_set(ready,0);
            noc_async_read(get_noc_addr(sx,sy,act),act,kt*asize);
            ACT_BARRIER();
            noc_semaphore_inc(get_noc_addr(sx,sy,ack_addr),1);
        }
#endif
        cb_push_back(INK_STREAM_INPUT ? 9 : 0,kt);
#endif
#ifdef INK_GATE_SPAN
        // Each half of K has six panels. Each panel is three consecutive
        // tiles from each of 36 K rows in a single bank. Alternate banks
        // and release one complete group of panels at a time. On repeated
        // routes the ring wraps to exactly the same data without a read.
        static_assert(nt == 72 && kt == 72 && strip == 18 && NUM_DRAM_BANKS == 8);
        static_assert(6 % INK_GATE_SPAN == 0 && INK_GATE_EARLY == 2);
        constexpr uint32_t panel = half * 3;
        constexpr uint32_t slot = INK_GATE_SPAN * panel;
        constexpr uint32_t packet = 6 * 576;
        for (uint32_t piece = 0; piece < 6; piece += INK_GATE_SPAN) {
            cb_reserve_back(weights_cb,slot);
            if (e != last_expert) {
                const uint32_t target=get_write_ptr(weights_cb);
                for (uint32_t off = 0; off < panel*wsize; off += packet) {
                    for (uint32_t item = 0; item < INK_GATE_SPAN; ++item) {
                        const uint32_t j = item ^ (INK_GATE_SPAN == 1 ? 0u : band & 1u);
                        const uint32_t chunk = piece + j;
                        const uint32_t bank = column/9 + (chunk%2)*4;
                        const uint32_t page = ((e*3+chunk/2)*kt+offset)*24+bank;
                        noc_async_read<packet>(w.get_noc_addr(page)+off,target+j*panel*wsize+off,packet);
                    }
                }
                noc_async_read_barrier();
            }
            cb_push_back(weights_cb,slot);
        }
#ifdef OUTPUT_SIDE
        if (group > first) drain(group-1);
#endif
#elif INK_PREFETCH
        // A run's first block: its weights (read since the previous run started) to the compute core, then the
        // next run's into the other slot; the reservation waits until the compute core has left the run before.
        if (group==first || e!=expert[group-1]) {
            noc_async_read_barrier_with_trid(WEIGHT_TRID);
            cb_push_back(weights_cb,half*strip);
            uint32_t next=group+1;
            while(next<end && expert[next]==e) ++next;
            if(next<end) issue(expert[next]);
        }
#endif
#if defined(OUTPUT_SIDE) && INK_GATE_EARLY != 2
#ifdef FUSED_SWIGLU
        constexpr uint32_t width=strip/2, cols=nt/2;
#else
        constexpr uint32_t width=strip, cols=nt;
#endif
#if INK_DOWN_ROW
        cb_wait_front(2,32);
        for(uint32_t r=0;r<32;++r)
#ifdef INK_STRIPE_ROWS
            emit(group*32+r,column,get_read_ptr(2)+r*strip*64);
#else
            write_row(out,group*32+r,column,nt,get_read_ptr(2)+r*strip*64,strip*64);
#endif
        noc_async_write_barrier();cb_pop_front(2,32);
#else
        cb_wait_front(2,width);
        for(uint32_t j=0;j<width;++j)
            noc_async_write(get_read_ptr(2)+j*osize,out.get_noc_addr(group*cols+feature(j)),osize);
        noc_async_write_barrier(); cb_pop_front(2,width);
#endif
#endif
        last_expert = e;
    }
#if INK_PREFETCH
    noc_async_read_set_trid(0);              // the next program's reads carry no id of ours
#endif
#ifdef OUTPUT_SIDE
#if INK_GATE_EARLY == 2
    if (end > first) drain(end-1);
#endif
#ifdef INK_PAD_LABELS
    // The input reader's labels live in CB3. Only the output side uses
    // CB6, and it has now read its final expert ID.
    static_assert(metadata_cb == 6 && GROUPS*2 >= 2048);
    const uint32_t zero=meta;
#else
    const uint32_t zero=get_write_ptr(7);
#endif
    auto* tile=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero);
    for(uint32_t i=0;i<osize/4;++i) tile[i]=0;
    const uint32_t start_pad=active+(GROUPS-active)*band/BANDS;
    const uint32_t end_pad=active+(GROUPS-active)*(band+1)/BANDS;
#ifdef FUSED_SWIGLU
    constexpr uint32_t pad_width=strip/2, pad_cols=nt/2;
#else
    constexpr uint32_t pad_width=strip, pad_cols=nt;
#endif
#if INK_DOWN_ROW
    for(uint32_t g=start_pad;g<end_pad;++g)for(uint32_t r=0;r<32;++r)
#ifdef INK_STRIPE_ROWS
        emit(g*32+r,column,zero);
#else
        write_row(out,g*32+r,column,nt,zero,strip*64);
#endif
#else
    for(uint32_t g=start_pad;g<end_pad;++g)
        for(uint32_t j=0;j<pad_width;++j)
            noc_async_write(zero,out.get_noc_addr(g*pad_cols+feature(j)),osize);
#endif
    noc_async_write_barrier();
#endif

}
