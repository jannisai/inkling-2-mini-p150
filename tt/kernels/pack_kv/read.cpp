// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr auto pages_args = TensorAccessorArgs<0>();
constexpr auto pos_args = TensorAccessorArgs<pages_args.next_compile_time_args_offset()>();
constexpr auto key_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
constexpr auto value_args = TensorAccessorArgs<key_args.next_compile_time_args_offset()>();
inline auto words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}
}

// SPDX-License-Identifier: MIT
// Exact native BFP4 quantization of a BF16 row. The three-grid error
// comparison reduces to two possible grids. Measure absolute input in
// 1/512 of a step so all decisions are exact integers for BF16 values.
#include <stdint.h>
namespace inkling_row {
constexpr int nearest(int m, int width) {
    const int div=1<<width;
    const int q=(m+div/2-1+((m>>width)&1))>>width;
    return q>7?7:q;
}
constexpr unsigned flag(int v){return v?(8u|unsigned(v)):0u;}
constexpr uint32_t item(unsigned index) {
    const unsigned diff=index>>7;
    // At exponent gaps of five or more both grids always round to zero.
    const int x=diff<5 ? int(((128u+(index&127))<<4)>>diff) : 0;
    const int q=nearest(x,9), f=nearest(x,8);
    // Difference in squared errors, in 1/512 of step^2. The fine grid
    // can save at most 128 units per value. Losing 2048 on one value
    // cannot be offset by the other fifteen, even if they are all ties.
    const int change=(f-2*q)*(128*(f+2*q)-x);
    const unsigned d=unsigned((change>2048?2048:change)+128);
    // Full bytes for all 16 values sum to at most 4080. They can be
    // added alongside the high error fields without a cross-field carry.
    return (d<<12)|(flag(f)<<4)|flag(q);
}
struct Cache {
    uint32_t row[641];
    constexpr Cache():row{} {
        for(unsigned j=0;j<641;j++)row[j]=item(j);
    }
};
static constexpr Cache cache{};
template<unsigned mode,class Input,class Output>
inline uint32_t face(Input src,Output dst) {
    uint32_t mx0=0,mx1=0,u[8];
    #pragma GCC unroll 8
    for(unsigned i=0;i<8;i++){
        const uint32_t v=src[i];
        u[i]=v;
        const uint32_t a=v&32767u, b=(v>>16)&32767u;
        mx0=a>mx0?a:mx0;
        mx1=b>mx1?b:mx1;
    }
    const uint32_t peak=mx0>mx1?mx0:mx1;
    const uint32_t exponent=peak>>7;
    // The double step can improve on the regular step only above 7.5
    // steps, where code 8 is closer than code 7. At that peak the
    // half step loses more on the peak alone than it can recover.
    const unsigned up=(mode==2 && (peak&127)>112 && exponent>0 && exponent<254);
    const uint32_t base=exponent+up;
    uint32_t sums=0, raw[16];
    #pragma GCC unroll 4
    for(unsigned i=0;i<8;i++){
        #pragma GCC unroll 2
        for(unsigned half=0;half<2;half++){
            const uint32_t v=(u[i]>>(16*half))&65535u;
            const uint32_t exp=(v>>7)&255;
            const uint32_t gap=base-exp;
            const uint32_t index=(gap<5 && exp)?((gap<<7)|(v&127)):640u;
            const uint32_t word=cache.row[index];
            sums+=word;
            raw[2*i+half]=word&(0x77u|((0u-(v>>15))&0x88u));
        }
    }
    // Prefer the original exponent on a tie, including when it is
    // the fine candidate relative to a doubled step.
    const unsigned fine=mode==2 && base>1 && (sums>>12)<(16*128+up);
    #pragma GCC unroll 2
    for(unsigned w=0;w<2;w++){
        uint32_t codes=0;
        #pragma GCC unroll 8
        for(unsigned j=0;j<8;j++){
            codes|=((raw[8*w+j]>>(4*fine))&15u)<<(4*j);
        }
        dst[w]=codes;
    }
    return base-fine;
}
} // namespace inkling_row
template <uint32_t mode>
inline void pack_rows(uint32_t src, uint32_t dst, uint32_t pairs) {
    auto* a=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    auto* b=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (uint32_t off=0; off<16; ++off) b[off]=0;
    for (uint32_t r=0; r<2*pairs; ++r) {
        const uint32_t first=(r >> 4)*32+(r&15);
        for (uint32_t lane=first;lane<first+32;lane+=16){
            const uint32_t e=inkling_row::face<mode>(a+8*lane,b+16+2*lane);
            b[lane>>2]=b[lane>>2]|(e<<(8*(lane&3)));
        }
    }
}

void kernel_main() {
    const uint32_t kind = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    cb_reserve_back(3, 1);
    cb_reserve_back(0, 1);
    const uint32_t st = get_write_ptr(3);
    const uint32_t tile = get_write_ptr(0);
    for (uint32_t r = 0; r < rows; ++r) {
        const auto pos = TensorAccessor(pos_args, get_arg_val<uint32_t>(5 + 3*r));
        noc_async_read(pos.get_noc_addr(0), st + 64*r, 4);
    }
    for (uint32_t p = 0; p < 2048; p += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), tile + p, 2048-p < MEM_ZEROS_SIZE ? 2048-p : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t entry = words(st + 64*r)[0] / 64;
        const auto table = TensorAccessor(pages_args, get_arg_val<uint32_t>(6 + 3*r));
        noc_async_read(table.get_noc_addr(0, (entry / 16) * 64), st + 512 + 64*r, 64);
    }
    // A work item is two adjacent KV heads at the same dimension tile.
    // BF16 source and staging rows both start on a 64-byte boundary.
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t src = get_arg_val<uint32_t>(4 + 3*r);
        for (uint32_t j = 0; j < count; ++j) {
            const uint32_t work = first + j;
            const auto v = kind ? TensorAccessor(value_args, src, 2048).get_noc_addr(work / 4)
                                : TensorAccessor(key_args, src, 2048).get_noc_addr(work / 4);
            const uint32_t pair = j * rows + r;
            const uint32_t dst = tile + (pair / 8) * 1024 + (pair % 8) * 64;
            noc_async_read(v + (work % 4) * 64, dst, 64);
            noc_async_read(v + (work % 4) * 64 + 512, dst + 512, 64);
        }
    }
    noc_async_read_barrier();
    const uint32_t method=get_arg_val<uint32_t>(28);
    if (method) {
        invalidate_l1_cache();
        const uint32_t target = kind ? 5 : 1;
        cb_reserve_back(target,1);
        const uint32_t packed=get_write_ptr(target);
        if (method==1) pack_rows<1>(tile,packed,rows*count);
        else pack_rows<2>(tile,packed,rows*count);
        cb_push_back(target,1);
    }
    cb_push_back(0, 1);
    invalidate_l1_cache();
    cb_reserve_back(2, 1);
    auto info = words(get_write_ptr(2));
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t pos = words(st + 64*r)[0];
        const uint32_t page = words(st + 512 + 64*r)[(pos / 64) % 16];
        info[r] = page * 64 + (pos % 64);
    }
    cb_push_back(2, 1);
}
