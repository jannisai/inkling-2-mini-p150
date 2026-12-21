// SPDX-License-Identifier: MIT
// Keep a 32-query tile on the worker. Read only the union of causal keys that
// those rows see. Each group of query heads uses its single KV head directly.
#include "api/dataflow/dataflow_api.h"
#ifdef BIAS_INTERIOR
// A full causal interior tile has no masked positions. For row r its
// distances descend through two adjacent 16-element segments.
template <uint32_t row>
inline void copy_diagonal_row(volatile tt_l1_ptr uint32_t* dst,
                              const volatile tt_l1_ptr uint32_t* current,
                              const volatile tt_l1_ptr uint32_t* previous) {
    constexpr uint32_t offset = row * 16;
    #pragma GCC unroll 16
    for (uint32_t c = 0; c < 16; ++c) {
        const uint32_t value = c <= row ? current[offset + row - c]
                                        : previous[offset + 16 + row - c];
        dst[offset + c] = value & 0xffffe000u;
    }
    if constexpr (row < 15) copy_diagonal_row<row + 1>(dst, current, previous);
}
#endif

void kernel_main() {
    constexpr uint32_t rows=get_compile_time_arg_val(0), heads=get_compile_time_arg_val(1);
    constexpr uint32_t kv=get_compile_time_arg_val(2), extent=get_compile_time_arg_val(3);
    constexpr uint32_t window=get_compile_time_arg_val(4), qt=rows/32;
    constexpr auto qa=TensorAccessorArgs<5>();
    constexpr auto ka=TensorAccessorArgs<qa.next_compile_time_args_offset()>();
    constexpr auto va=TensorAccessorArgs<ka.next_compile_time_args_offset()>();
    constexpr auto ra=TensorAccessorArgs<va.next_compile_time_args_offset()>();
    constexpr auto sa=TensorAccessorArgs<ra.next_compile_time_args_offset()>();
    const auto q=TensorAccessor(qa,get_arg_val<uint32_t>(0),4096);
    const auto k=TensorAccessor(ka,get_arg_val<uint32_t>(1),4096);
    const auto v=TensorAccessor(va,get_arg_val<uint32_t>(2),4096);
#ifdef LOCAL_RELATIVE
    constexpr auto wa=TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    const auto rel=TensorAccessor(ra,get_arg_val<uint32_t>(3),4096);
    const auto rw=TensorAccessor(wa,get_arg_val<uint32_t>(7),4096);
#ifndef BIAS_WRITER
    cb_reserve_back(12,extent/32);
    for(uint32_t i=0;i<extent/32;++i)
        noc_async_read(rw.get_noc_addr(i),get_write_ptr(12)+i*4096,4096);
    noc_async_read_barrier(); cb_push_back(12,extent/32);
#endif
#else
    const auto rel=TensorAccessor(ra,get_arg_val<uint32_t>(3),extent*4);
#endif
    const auto sink=TensorAccessor(sa,get_arg_val<uint32_t>(4),heads*4);
#ifdef BIAS_WRITER
#ifdef LOCAL_RELATIVE
    constexpr auto oa=TensorAccessorArgs<wa.next_compile_time_args_offset()>();
    const auto out=TensorAccessor(oa,get_arg_val<uint32_t>(8),4096);
#else
    constexpr auto oa=TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    const auto out=TensorAccessor(oa,get_arg_val<uint32_t>(7),4096);
#endif
#endif
    const uint32_t first=get_arg_val<uint32_t>(5),step=get_arg_val<uint32_t>(6);
    constexpr uint32_t stride=(heads*4+63)/64*64;
    const uint32_t sb=get_write_ptr(10);
#ifndef LOCAL_RELATIVE
    const uint32_t rb=get_write_ptr(9);
    const auto* lookup=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rb);
#endif
    const auto* sinks=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sb);
#ifdef SHARE_KEYS
    for(uint32_t index=0;;++index) {
        const uint32_t job=(first+index/3*step)*3+index%3;
        if(job>=qt*heads) break;
#else
    for(uint32_t job=first;job<qt*heads;job+=step) {
#endif
        const uint32_t h=job%heads, tile=job/heads, vh=h/(heads/kv);
        const uint32_t low=window && 32*tile+1>window ? (32*tile+1-window)/32 : 0;
#ifndef BIAS_WRITER
#ifdef LOCAL_RELATIVE
        cb_reserve_back(11,1);
        noc_async_read(rel.get_noc_addr(h*qt+tile),get_write_ptr(11),4096);
        noc_async_read_barrier(); cb_push_back(11,1);
#endif
        cb_reserve_back(0,4);
        for(uint32_t d=0;d<4;++d)
            noc_async_read(q.get_noc_addr((h*qt+tile)*4+d),get_write_ptr(0)+d*4096,4096);
        noc_async_read_barrier(); cb_push_back(0,4);
#ifdef SHARE_KEYS
        if(job%3==0) {
            constexpr uint32_t max_keys=(window/32+1)<qt?window/32+1:qt;
            cb_reserve_back(1,max_keys*4);
            const uint32_t ptr=get_write_ptr(1);
            for(uint32_t key=low;key<=tile;++key) for(uint32_t d=0;d<4;++d)
                noc_async_read(k.get_noc_addr((vh*4+d)*qt+key),ptr+((key-low)*4+d)*4096,4096);
            noc_async_read_barrier(); cb_push_back(1,max_keys*4);
        }
#elif defined(KEY_BLOCK)
        for(uint32_t first_key=low;first_key<=tile;first_key+=KEY_BLOCK) {
            cb_reserve_back(1,4*KEY_BLOCK);
            const uint32_t ptr=get_write_ptr(1);
            for(uint32_t d=0;d<4;++d) {
                for(uint32_t j=0;j<KEY_BLOCK;++j) {
                    const uint32_t key=first_key+j<=tile?first_key+j:tile;
                    noc_async_read(k.get_noc_addr((vh*4+d)*qt+key),ptr+(d*KEY_BLOCK+j)*4096,4096);
                }
            }
            noc_async_read_barrier(); cb_push_back(1,4*KEY_BLOCK);
        }
#else
        for(uint32_t kt=low;kt<=tile;++kt) {
            cb_reserve_back(1,4);
            for(uint32_t d=0;d<4;++d)
                noc_async_read(k.get_noc_addr((vh*4+d)*qt+kt),get_write_ptr(1)+d*4096,4096);
            noc_async_read_barrier(); cb_push_back(1,4);
        }
#endif
#endif
#if !defined(PARALLEL_BIAS) || defined(BIAS_WRITER)
        for(uint32_t r=0;r<32;++r) {
            const uint32_t row=tile*32+r;
#ifndef LOCAL_RELATIVE
            noc_async_read(rel.get_noc_addr(row*heads+h),rb+r*extent*4,extent*4);
#endif
            noc_async_read(sink.get_noc_addr(row),sb+r*stride,heads*4);
        }
        noc_async_read_barrier(); invalidate_l1_cache();
#ifdef LOCAL_RELATIVE
        cb_wait_front(9,extent/32);
        invalidate_l1_cache();
        const auto* lookup=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(9));
#endif
        for(uint32_t kt=low;kt<=tile+1;++kt) {
            cb_reserve_back(2,1);
            auto* mask=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(2));
#ifdef BIAS_INTERIOR
            const uint32_t lag = tile - kt;
            if (kt < tile && lag * 32 + 31 < extent && (!window || lag * 32 + 31 < window)) {
                for (uint32_t face = 0; face < 4; ++face) {
                    const uint32_t half_row = face / 2;
                    const uint32_t segment = lag * 2 + half_row - face % 2;
                    const auto* current = lookup + (segment / 2) * 1024 + half_row * 512 + (segment % 2) * 256;
                    const auto* previous = lookup + ((segment - 1) / 2) * 1024 + half_row * 512 + ((segment - 1) % 2) * 256;
                    copy_diagonal_row<0>(mask + face * 256, current, previous);
                }
                cb_push_back(2,1);
                continue;
            }
#endif
            for(uint32_t face=0;face<4;++face) {
                for(uint32_t row=0;row<16;++row) {
                    const uint32_t r=(face/2)*16+row;
                    const int32_t d0=int32_t((tile-kt)*32+r)-int32_t((face%2)*16);
#ifdef BIAS_ROWS
                    auto* target=mask+face*256+row*16;
                    const int32_t last=d0-15;
                    if(kt<=tile && last>=0 && uint32_t(d0)<extent && (!window || uint32_t(d0)<window)) {
#ifdef LOCAL_RELATIVE
                        const uint32_t first_span=(uint32_t(d0)%16)+1;
                        const uint32_t lane=(r/16)*512+(r%16)*16;
                        const uint32_t p=uint32_t(d0)/32*1024+(uint32_t(d0)%32)/16*256+lane+uint32_t(d0)%16;
                        for(uint32_t c=0;c<first_span;++c) target[c]=lookup[p-c]&0xffffe000u;
                        if(first_span<16) {
                            const uint32_t next=uint32_t(d0)-first_span;
                            const uint32_t j=next/32*1024+(next%32)/16*256+lane+15;
                            for(uint32_t c=first_span;c<16;++c) target[c]=lookup[j-(c-first_span)]&0xffffe000u;
                        }
#else
                        const uint32_t p=r*extent+uint32_t(d0);
                        for(uint32_t c=0;c<16;++c) target[c]=lookup[p-c]&0xffffe000u;
#endif
                        continue;
                    }
                    if(kt==tile+1 || d0<0 || (window && last>=int32_t(window))) {
                        for(uint32_t c=0;c<16;++c) target[c]=0xff7fffffu;
                        if(kt==tile+1 && face%2==0) target[0]=sinks[r*(stride/4)+h];
                        continue;
                    }
                    if(last>=int32_t(extent) && (!window || uint32_t(d0)<window)) {
                        for(uint32_t c=0;c<16;++c) target[c]=0;
                        continue;
                    }
#endif
                    for(uint32_t c=0;c<16;++c) {
                        const int32_t dist=d0-int32_t(c);
                        uint32_t val=0xff7fffffu;
                        if(kt==tile+1) {
                            if((face%2)*16+c==0) val=sinks[r*(stride/4)+h];
                        } else if(dist>=0 && (!window || uint32_t(dist)<window)) {
                            uint32_t index;
#ifdef LOCAL_RELATIVE
                            index=uint32_t(dist)/32*1024+(r/16*2+(uint32_t(dist)%32)/16)*256+(r%16)*16+uint32_t(dist)%16;
#else
                            index=r*extent+uint32_t(dist);
#endif
                            val=uint32_t(dist)<extent ? lookup[index]&0xffffe000u : 0;
                        }
                        mask[face*256+row*16+c]=val;
                    }
                }
            }
            cb_push_back(2,1);
        }
#ifdef LOCAL_RELATIVE
        cb_pop_front(9,extent/32);
#endif
#endif
#ifdef BIAS_WRITER
        const uint32_t pos=(h*qt+tile)*4;
        cb_wait_front(8,4);
        for(uint32_t d=0;d<4;++d)
            noc_async_write(get_read_ptr(8)+d*4096,out.get_noc_addr(pos+d),4096);
        noc_async_write_barrier(); cb_pop_front(8,4);
#else
        for(uint32_t kt=low;kt<=tile;++kt) {
            cb_reserve_back(7,4);
            for(uint32_t d=0;d<4;++d)
                noc_async_read(v.get_noc_addr((vh*qt+kt)*4+d),get_write_ptr(7)+d*4096,4096);
            noc_async_read_barrier(); cb_push_back(7,4);
        }
#endif
    }
}
