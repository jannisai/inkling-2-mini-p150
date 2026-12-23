// SPDX-License-Identifier: MIT
// Each data-movement processor owns disjoint source and destination pages.
// No workers share scratch memory, synchronization state or output groups.
#include "api/dataflow/dataflow_api.h"
#include <stdint.h>
// SPDX-License-Identifier: MIT
// A 32x32 P150 FP32 tile in face order becomes one native BFP4_B tile.
// Each group of 16 chooses one exponent. Emit one 32-bit word per eight codes.
// round_grid=1 uses the incoming peak exponent; 2 minimizes squared error
// over that exponent and the two neighbors. No FP instructions are required.

#include <stdint.h>
namespace inkling_round {

inline __attribute__((always_inline)) uint32_t round20(uint32_t x, uint32_t bits) {
    const uint32_t r = (x + ((1u << (bits - 1)) - 1u) + ((x >> bits) & 1u)) >> bits;
    return r < 8 ? r : 7;
}


// A lane chooses a half step (fine), a regular step, or a double step
// (coarse). The peak bounds the benefit of clipping. A
// coarse code at 8 is closer than 7 only above 7.5. Below this point
// there is no benefit to testing the coarse grid. Conversely a peak at
// or above 5.5 costs at least 3.75 extra on the fine grid (limit 3.5).
// The other 15 lanes can each recover at most 0.25, so it cannot win.
// Ties go to the regular grid. Preserve the integer reference's exact
// branch at a boundary by using strict comparisons throughout.
template<int alternative, class Input, class Output>
inline __attribute__((always_inline)) uint32_t pick(Input src, Output dst, uint32_t exponent) {
    uint32_t regular[2], alt[2];
    int32_t diff=0;
    #pragma GCC unroll 2
    for (uint32_t pair=0;pair<2;pair++) {
        uint32_t a=0,b=0;
        #pragma GCC unroll 2
        for(uint32_t lane=0;lane<8;lane++) {
            const uint32_t v=src[8*pair+lane];
            const uint32_t e=(v>>23)&255;
            const uint32_t m=0x800000u|(v&0x7fffffu);
            const uint32_t r=exponent-e;
            const uint32_t d=(r<5 ? r:5)+1;
            const uint32_t x=e?((m>>d)|uint32_t((m<<(32-d))!=0)):0u;
            const uint32_t s=(v>>28)&8, bit=4*lane;
            const uint32_t q=round20(x,20);
            a|=(q|(s&(0u-uint32_t(q!=0))))<<bit;
            if constexpr (alternative!=0) {
                const uint32_t p=round20(x,20+alternative);
                b|=(p|(s&(0u-uint32_t(p!=0))))<<bit;
                const int32_t t=alternative<0 ? int32_t(p) : int32_t(p*4);
                const int32_t u=int32_t(q*2);
                // (t/2-X)^2 - (u/2-X)^2, measured in 2^-20 units.
                diff+=(t-u)*(((t+u)<<18)-int32_t(x));
            }
        }
        regular[pair]=a;
        if constexpr (alternative!=0)alt[pair]=b;
    }
    if constexpr (alternative!=0) {
        if (diff<0) {
            dst[0]=alt[0];dst[1]=alt[1];return exponent+alternative;
        }
    }
    dst[0]=regular[0];dst[1]=regular[1];return exponent;
}
template<uint32_t round_grid,class Input,class Output>
inline __attribute__((always_inline)) uint32_t group16(Input src,Output dst) {
    uint32_t peak=0;
    #pragma GCC unroll 4
    for(uint32_t i=0;i<16;++i){
        const uint32_t v=src[i]&0x7fffffffu;
        peak=peak>v ? peak:v;
    }
    const uint32_t e=peak>>23;
    if constexpr (round_grid==2) {
        const uint32_t fraction=peak&0x7fffffu;
        if(fraction<0x300000u && e>1)return pick<-1>(src,dst,e);
        if(fraction>0x700000u && e<254)return pick<1>(src,dst,e);
    }
    return pick<0>(src,dst,e);
}
template <uint32_t round_grid, class Input, class Output>
inline void pack32(Input src, Output dst) {
    for (uint32_t h=0; h<16; ++h) {
        uint32_t exp4=0;
        for (uint32_t j=0; j<4; ++j) {
            uint32_t group=h*4+j;
            exp4 |= group16<round_grid>(src+group*16,dst+16+group*2) << (j*8);
        }
        dst[h]=exp4;
    }
}
}

void kernel_main() {
    constexpr uint32_t side = get_compile_time_arg_val(0);
    constexpr uint32_t mode = get_compile_time_arg_val(1);
    constexpr uint32_t batch = get_compile_time_arg_val(2);
    constexpr auto in_spec = TensorAccessorArgs<3>();
    constexpr auto out_spec = TensorAccessorArgs<in_spec.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(in_spec, get_arg_val<uint32_t>(0), 4096);
    const auto dst = TensorAccessor(out_spec, get_arg_val<uint32_t>(1), 576);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t end = get_arg_val<uint32_t>(3);
    const uint32_t stride = get_arg_val<uint32_t>(4);
    constexpr uint32_t xcb = 2*side, ycb = 2*side+1;
    cb_reserve_back(xcb,batch);
    cb_reserve_back(ycb,batch);
    const uint32_t input=get_write_ptr(xcb);
    const uint32_t output=get_write_ptr(ycb);
    for (uint32_t t=first; t<end; t+=batch*stride) {
        uint32_t count=0;
        for (uint32_t i=0; i<batch && t+i*stride<end; ++i) {
            noc_async_read(src.get_noc_addr(t+i*stride), input+4096*i, 4096);
            ++count;
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t i=0; i<count; ++i) {
            auto* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(input+4096*i);
            auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(output+576*i);
            inkling_round::pack32<mode>(in,out);
            noc_async_write(output+576*i, dst.get_noc_addr(t+i*stride), 576);
        }
        noc_async_write_barrier();
    }
    cb_push_back(ycb,batch);
    cb_push_back(xcb,batch);
}
