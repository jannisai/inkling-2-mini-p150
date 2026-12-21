// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

static inline uint16_t bf16(uint32_t value) {
    return uint16_t((value + 0x7fffu + ((value >> 16) & 1u)) >> 16);
}

void kernel_main() {
    constexpr uint32_t heads=get_compile_time_arg_val(0), extent=get_compile_time_arg_val(1);
    constexpr uint32_t qt=get_compile_time_arg_val(2), kt=get_compile_time_arg_val(3);
    constexpr uint32_t dummy=get_compile_time_arg_val(4), window=get_compile_time_arg_val(5);
    constexpr auto ra=TensorAccessorArgs<6>();
    constexpr auto sa=TensorAccessorArgs<ra.next_compile_time_args_offset()>();
    constexpr auto oa=TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    const auto rel=TensorAccessor(ra,get_arg_val<uint32_t>(0),extent*4);
    const auto sink=TensorAccessor(sa,get_arg_val<uint32_t>(1),heads*4);
    const auto out=TensorAccessor(oa,get_arg_val<uint32_t>(2),2048);
    const uint32_t first=get_arg_val<uint32_t>(3), offset=get_arg_val<uint32_t>(4);
    const uint32_t worker=get_arg_val<uint32_t>(5), workers=get_arg_val<uint32_t>(6);
    constexpr uint32_t sink_stride=(heads*4+63)/64*64;
    const uint32_t rb=get_write_ptr(0), sb=get_write_ptr(1), ob=get_write_ptr(2);
    const auto* table=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rb);
    const auto* sinks=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sb);
    for(uint32_t job=worker;job<heads*qt;job+=workers) {
        const uint32_t h=job/qt, row0=first+(job%qt)*32;
        for(uint32_t r=0;r<32;++r) {
            noc_async_read(rel.get_noc_addr((row0+r)*heads+h),rb+r*extent*4,extent*4);
            noc_async_read(sink.get_noc_addr(row0+r),sb+r*sink_stride,heads*4);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for(uint32_t col=0;col<kt;++col) {
            const uint32_t addr=ob+(col%4)*2048;
            auto* dst=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr);
#ifdef COMPACT_BAND
            // 0 sink, 1..extent/32+1 relative diagonals, then far-zero and fully blocked.
            const int32_t lag = col==kt-2 ? int32_t(extent+32) : int32_t(col*32)-32;
            const bool blocked = col==0 || col==kt-1 || (window && lag-31>=int32_t(window));
#else
            const int32_t q0=int32_t(offset+row0), k0=int32_t(col*32)-int32_t(dummy);
            const int32_t lag=q0-k0;
            const bool blocked=(k0<0 || lag < -31 || (window && lag-31>=int32_t(window)));
#endif
            if(blocked || lag-31>=int32_t(extent)) {
                auto* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
                const uint32_t fill = blocked ? 0xff80ff80u : 0u;
                for(uint32_t i=0;i<512;++i) words[i]=fill;
                if(col==0) {
                    for(uint32_t r=0;r<32;++r)
                        dst[(r/16)*512+(r%16)*16]=bf16(sinks[r*(sink_stride/4)+h]);
                }
            } else if(lag>=32 && lag+31<int32_t(extent) && (!window || lag+31<int32_t(window))) {
                auto* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
                for(uint32_t face=0;face<4;++face) for(uint32_t row=0;row<16;++row) {
                    const uint32_t r=(face/2)*16+row;
                    const uint32_t hi=r*extent+uint32_t(lag)+r-(face%2)*16;
                    #pragma GCC unroll 8
                    for(uint32_t pair=0;pair<8;++pair) {
                        const uint32_t a=bf16(table[hi-2*pair]&0xffffe000u);
                        const uint32_t b=bf16(table[hi-2*pair-1]&0xffffe000u);
                        words[face*128+row*8+pair]=a|(b<<16);
                    }
                }
            } else {
                for(uint32_t face=0;face<4;++face) for(uint32_t row=0;row<16;++row) {
                    const uint32_t r=(face/2)*16+row;
                    for(uint32_t c=0;c<16;++c) {
                        const int32_t d=lag+int32_t(r)-int32_t((face%2)*16+c);
                        uint16_t value=0xff80u;
                        if(d>=0 && (!window || d<int32_t(window)))
                            value=d<int32_t(extent) ? bf16(table[r*extent+uint32_t(d)] & 0xffffe000u) : 0u;
                        dst[face*256+row*16+c]=value;
                    }
                }
            }
            noc_async_write(addr,out.get_noc_addr(job*kt+col),2048);
            if(col%4==3) noc_async_write_barrier();
        }
        noc_async_write_barrier();
    }
}
