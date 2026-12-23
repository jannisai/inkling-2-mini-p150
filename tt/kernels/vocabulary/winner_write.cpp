// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

// The rank order is checked over all BF16 patterns by the host. Map
// saturation explicitly because SFPU division can reverse adjacent inputs.
static inline uint32_t score(uint32_t bits) {
    constexpr uint32_t zero_plus = get_compile_time_arg_val(3);
    constexpr uint32_t zero_minus = get_compile_time_arg_val(4);
    constexpr uint32_t cutoff = get_compile_time_arg_val(5);
    const uint32_t neg = bits >> 15;
    uint32_t v = bits & 0x7fffu;
    if (v >= cutoff) {
        const uint32_t ix = v - cutoff < 64 ? v - cutoff : 63;
        const uint32_t codes = get_arg_val<uint32_t>(6 + ix/4);
        v = cutoff + ((codes >> (8*(ix%4))) & 255);
    }
    if (v <= (neg ? zero_minus : zero_plus)) return 32768u;
    return neg ? 32768u - v : 32768u + v;
}

void kernel_main() {
    constexpr uint32_t kt = get_compile_time_arg_val(0);
    constexpr uint32_t strip = get_compile_time_arg_val(1);
    constexpr uint32_t width = get_compile_time_arg_val(2);
    constexpr uint32_t m = get_compile_time_arg_val(6);
    static_assert(m>=1 && m<=32);
    constexpr auto xacc = TensorAccessorArgs<7>();
    constexpr auto yacc = TensorAccessorArgs<xacc.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xacc, get_arg_val<uint32_t>(0), 2048);
    const auto y = TensorAccessor(yacc, get_arg_val<uint32_t>(1), 256);
    uint32_t col = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3);
    const uint32_t step = get_arg_val<uint32_t>(4);
    const uint32_t worker = get_arg_val<uint32_t>(5);
    cb_reserve_back(0,kt);
    const uint32_t dst = get_write_ptr(0);
#ifdef GENERATED_MASK
    // The existing 64-byte target input row has 13 spare words. Read it
    // concurrently with the activation, without changing the trace inputs.
    constexpr auto mask_acc = TensorAccessorArgs<yacc.next_compile_time_args_offset()>();
    const auto controls = TensorAccessor(mask_acc, get_arg_val<uint32_t>(22), 64);
    const auto first_row = get_arg_val<uint32_t>(23);
    cb_reserve_back(4, 1);
    const uint32_t masks = get_write_ptr(4);
    for (uint32_t r=0; r<m; ++r)
        noc_async_read(controls.get_noc_addr(first_row+r), masks+r*64, 64);
#endif
    for (uint32_t k = 0; k < kt; ++k)
        noc_async_read_tile(k, x, dst + k*2048);
    noc_async_read_barrier();
    cb_push_back(0,kt);
#ifdef GENERATED_MASK
    invalidate_l1_cache();
    const auto* ids = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(masks);
    uint32_t lengths[m];
    for(uint32_t r=0; r<m; ++r) lengths[r] = ids[16*r+3];
#endif
    uint32_t val[m]={}, idx[m]={};
    for (uint32_t t=0; t<n; ++t, col+=step) {
        cb_wait_front(2,strip);
        const uint32_t src = get_read_ptr(2);
        for (uint32_t j=0; j<strip; ++j) {
            uint32_t token = (col + j*8)*32;
            if (token >= width) continue;
            const auto* base=reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(src+j*2048);
            for (uint32_t r=0; r<m; ++r) {
                uint32_t win=val[r], at=idx[r];
                int32_t floor = win >= 32768 ? int32_t(win) : -1;
                for (uint32_t face=0; face<2; ++face) {
                    const auto* in=base + 256*face + 16*r + (r/16)*256;
                    const uint32_t begin=token+16*face;
                    if (begin>=width) break;
                    const uint32_t size=(width-begin<16) ? width-begin : 16;
                    #pragma GCC unroll 4
                    for (uint32_t k=0; k<size; ++k) {
                        const uint32_t bits=in[k];
                        // Positive raw magnitude upper-bounds its rank offset. A
                        // negative input never beats a zero or positive winner.
                        if (int32_t(bits ^ 32768u)<=floor) continue;
#ifdef GENERATED_MASK
                        // Only a token which could set a new maximum needs a lookup.
                        if (lengths[r]) {
                            bool excluded = false;
                            for(uint32_t p=0; p<lengths[r] && p<12; ++p)
                                if (ids[16*r+4+p] == begin+k) { excluded = true; break; }
                            if (excluded) continue;
                        }
#endif
                        const uint32_t q=score(bits);
                        if (q>win) { win=q; at=begin+k; floor=win>=32768 ? int32_t(win) : -1; }
                    }
                }
                val[r]=win;
                idx[r]=at;
            }
        }
        cb_pop_front(2,strip);
    }
    cb_reserve_back(3,1);
    const uint32_t src=get_write_ptr(3);
    auto* out=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    for (uint32_t r=0; r<m; ++r) {
        out[2*r]=val[r]; out[2*r+1]=idx[r];
    }
    for (uint32_t j=2*m; j<64; ++j) out[j]=0;
    noc_async_write(src,y.get_noc_addr(worker),256);
    noc_async_write_barrier();
}
