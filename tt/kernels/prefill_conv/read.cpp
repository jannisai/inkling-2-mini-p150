// SPDX-License-Identifier: MIT
// Read four causal shifts from the tiled input. A shifted face is at most two
// contiguous runs of sixteen FP32 columns, even when it crosses a tile row.
#include "api/dataflow/dataflow_api.h"
#ifndef INK_NARROW_STATIC
#define INK_NARROW_STATIC 0
#endif
void kernel_main() {
    constexpr uint32_t rows=get_compile_time_arg_val(0), cols=get_compile_time_arg_val(1);
    constexpr auto xp=TensorAccessorArgs<2>();
    constexpr auto wp=TensorAccessorArgs<xp.next_compile_time_args_offset()>();
    constexpr uint32_t stride=INK_NARROW_STATIC ? 32 : 64;
    constexpr uint32_t face_size=stride*16, tile_size=4*face_size;
    const auto x=TensorAccessor(xp,get_arg_val<uint32_t>(0),tile_size);
    const auto w=TensorAccessor(wp,get_arg_val<uint32_t>(1),4096);
#ifdef DYNAMIC_TAPS
    constexpr auto dp=TensorAccessorArgs<wp.next_compile_time_args_offset()>();
    const auto dyn=TensorAccessor(dp,get_arg_val<uint32_t>(4),4096);
#endif
#ifdef ADD_RESIDUAL
    constexpr auto ap=TensorAccessorArgs<wp.next_compile_time_args_offset()>();
    const auto residual=TensorAccessor(ap,get_arg_val<uint32_t>(4),4096);
#endif
#ifdef HAS_HISTORY
#ifdef DYNAMIC_TAPS
    constexpr auto hp=TensorAccessorArgs<dp.next_compile_time_args_offset()>();
    constexpr uint32_t history_arg=5;
#elif defined(ADD_RESIDUAL)
    constexpr auto hp=TensorAccessorArgs<ap.next_compile_time_args_offset()>();
    constexpr uint32_t history_arg=5;
#else
    constexpr auto hp=TensorAccessorArgs<wp.next_compile_time_args_offset()>();
    constexpr uint32_t history_arg=4;
#endif
    const auto history=TensorAccessor(hp,get_arg_val<uint32_t>(history_arg),4096);
#endif
    const uint32_t first=get_arg_val<uint32_t>(2),end=get_arg_val<uint32_t>(3);
    const uint32_t scratch=get_write_ptr(3);
    uint32_t cached=cols;
    for(uint32_t job=first;job<end;++job) {
        const uint32_t col=job/rows, row=job%rows;
        cb_reserve_back(0,4);
        cb_reserve_back(1,4);
        if(col!=cached) {
            noc_async_read(w.get_noc_addr(col),scratch,4096);
            noc_async_read_barrier(); invalidate_l1_cache();
#if INK_CONV_FOLD
            // A four-row band needs one 16-channel vector of weights
            // replicated over the four time rows. One face holds the
            // vectors for all four lags. Keep this tile for the column.
            const uint32_t packed = get_write_ptr(1);
            noc_async_read_one_packet_set_state(get_noc_addr(scratch), 64);
            for (uint32_t face = 0; face < 2; ++face) {
                for (uint32_t lag = 0; lag < 4; ++lag) {
                    const uint32_t tap = scratch + face*1024 + (3-lag)*64;
#pragma GCC unroll 4
                    for (uint32_t r=0; r<4; ++r)
                        noc_async_read_one_packet_with_state(tap, packed+face*1024+lag*256+r*64);
                }
            }
            noc_async_read_barrier();
#elif INK_STENCIL_DMA
            // Broadcast the four static tap rows into all time rows. One
            // local transfer copies an entire face row without rounding.
            const uint32_t taps = get_write_ptr(1);
            noc_async_read_one_packet_set_state(get_noc_addr(scratch), 64);
            for (uint32_t lag=0; lag<4; ++lag) {
#ifdef DYNAMIC_TAPS
                const uint32_t tap = lag;
#else
                const uint32_t tap = 3-lag;
#endif
                for (uint32_t face=0; face<4; ++face) {
                    const uint32_t src = scratch + 1024*(face%2) + 64*tap;
                    const uint32_t dst = taps + 4096*lag + 1024*face;
                    #pragma GCC unroll 16
                    for (uint32_t r=0; r<16; ++r)
                        noc_async_read_one_packet_with_state(src, dst + 64*r);
                }
            }
            noc_async_read_barrier();
#else
            const auto* weights=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
            auto* rep=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(1));
            for(uint32_t lag=0;lag<4;++lag)
                for(uint32_t face=0;face<4;++face)
                    for(uint32_t r=0;r<16;++r)
                        for(uint32_t c=0;c<16;++c)
                            rep[lag*1024+face*256+r*16+c]=weights[(face%2)*256+
#ifdef DYNAMIC_TAPS
                                lag*16+c];
#else
                                (3-lag)*16+c];
#endif
#endif
            cached=col;
        }
#ifdef DYNAMIC_TAPS
        // The compact projection stores the four gains of each head next to
        // one another. All 128 channels of a head use the same gain.
        cb_reserve_back(5,4);
#if INK_COL_TAPS && TAP_CLEAR
        if (job - first < 2) {
            // Both CB5 banks are private. When reusing a bank only
            // column zero changes, the other lanes remain zero.
            for (uint32_t off=0;off<16384;off+=MEM_ZEROS_SIZE) {
                const uint32_t left = 16384 - off;
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE),get_write_ptr(5)+off,
                               left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
            }
        }
#endif
        const uint32_t db=get_write_ptr(4);
        noc_async_read(dyn.get_noc_addr(row),db,4096);
        noc_async_read_barrier(); invalidate_l1_cache();
        const auto* src=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(db);
        auto* expanded=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(5));
        const uint32_t head=col/4;
        for(uint32_t lag=0;lag<4;++lag) {
            const uint32_t column=head*4+lag;
            for(uint32_t r=0;r<32;++r) {
                const uint32_t pos=r/16*512+r%16*16;
                const uint32_t value=src[pos+column/16*256+column%16];
#if INK_COL_TAPS
                expanded[lag*1024+pos]=value;
#else
                for(uint32_t c=0;c<16;++c) {
                    expanded[lag*1024+pos+c]=value;
                    expanded[lag*1024+pos+256+c]=value;
                }
#endif
            }
        }
        cb_push_back(5,4);
#endif
#ifdef ADD_RESIDUAL
        cb_reserve_back(7,1);
        noc_async_read(residual.get_noc_addr(row*cols+col),get_write_ptr(7),4096);
#endif
        const uint32_t base=get_write_ptr(0);
#ifdef REUSE_STENCIL
        const uint32_t current=get_write_ptr(6)+(row%2)*tile_size;
        const uint32_t previous=get_write_ptr(6)+((row+1)%2)*tile_size;
        noc_async_read(x.get_noc_addr(row*cols+col),current,tile_size);
        if(job==first && row>0) noc_async_read(x.get_noc_addr((row-1)*cols+col),previous,tile_size);
#if defined(HAS_HISTORY) && INK_NARROW_STATIC
        // At row zero the previous ping-pong slot is unused. Bring in
        // both faces of the three FP32 rows widened from BF16 by prefill.
        if(row==0) {
            noc_async_read(history.get_noc_addr(col),previous,3*64);
            noc_async_read(history.get_noc_addr(col,1024),previous+3*64,3*64);
        }
#endif
        noc_async_read_barrier();
#if defined(HAS_HISTORY) && INK_NARROW_STATIC
        if(row==0) invalidate_l1_cache();
#endif
        noc_async_read(get_noc_addr(current),base,tile_size);
#else
        noc_async_read(x.get_noc_addr(row*cols+col),base,tile_size);
#endif
        for(uint32_t lag=1;lag<4;++lag) {
            for(uint32_t face=0;face<4;++face) {
                const uint32_t time=32*row+16*(face/2);
                const uint32_t dst=base+lag*tile_size+face*face_size;
                if(time==0) {
#ifdef HAS_HISTORY
                    for(uint32_t r=0;r<lag;++r) {
#if INK_NARROW_STATIC
                        const uint32_t offset=((face%2)*3+lag-1-r)*64;
                        auto* src=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(previous+offset);
                        auto* out=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst+r*stride);
                        for(uint32_t c=0;c<8;++c) {
                            out[c]=(src[2*c]>>16) | (src[2*c+1]&0xffff0000u);
                        }
#else
                        const uint32_t source=(face%2)*face_size+(lag-1-r)*stride;
                        noc_async_read(history.get_noc_addr(col,source),dst+r*stride,stride);
#endif
                    }
#else
                    auto* zero=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
                    for(uint32_t i=0;i<lag*(stride/4);++i) zero[i]=0;
#endif
                } else {
                    const uint32_t prior=time-lag;
                    const uint32_t f=(prior%32)/16*2+face%2;
#ifdef REUSE_STENCIL
                    const uint32_t tile=prior/32==row?current:previous;
                    noc_async_read(get_noc_addr(tile+f*face_size+(prior%16)*stride),dst,lag*stride);
#else
                    noc_async_read(x.get_noc_addr((prior/32)*cols+col,f*face_size+(prior%16)*stride),dst,lag*stride);
#endif
                }
#ifdef REUSE_STENCIL
                noc_async_read(get_noc_addr(current+face*face_size),dst+lag*stride,(16-lag)*stride);
#else
                noc_async_read(x.get_noc_addr(row*cols+col,face*face_size),dst+lag*stride,(16-lag)*stride);
#endif
            }
        }
        noc_async_read_barrier();
#ifdef ADD_RESIDUAL
        cb_push_back(7,1);
#endif
        cb_push_back(0,4);
        cb_push_back(1,4);
    }
}
