// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

// Monotone key for finite IEEE floats, including negative correction biases.
inline uint32_t ordered(uint32_t bits) {
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

void kernel_main() {
    constexpr auto la = TensorAccessorArgs<0>();
    constexpr auto ba = TensorAccessorArgs<la.next_compile_time_args_offset()>();
    constexpr auto ia = TensorAccessorArgs<ba.next_compile_time_args_offset()>();
    constexpr auto va = TensorAccessorArgs<ia.next_compile_time_args_offset()>();
    const auto logits = TensorAccessor(la, get_arg_val<uint32_t>(0), 4096);
    const auto bias = TensorAccessor(ba, get_arg_val<uint32_t>(1), 4096);
    const auto ids = TensorAccessor(ia, get_arg_val<uint32_t>(2), 16);
    const auto values = TensorAccessor(va, get_arg_val<uint32_t>(3), 4096);
#ifdef ROUTER_TILE
    const uint32_t row = get_arg_val<uint32_t>(4);
#else
    constexpr uint32_t row = 0;
#endif
    cb_reserve_back(0,1); cb_reserve_back(1,1);
    for (uint32_t t=0;t<4;++t) {
        for (uint32_t face=0;face<2;++face) {
            const uint32_t offset=t*128+face*64;
            noc_async_read(logits.get_noc_addr(t,row+face*1024), get_write_ptr(0)+offset,64);
            noc_async_read(bias.get_noc_addr(t,face*1024), get_write_ptr(1)+offset,64);
        }
    }
#ifdef ROUTER_ZERO_DMA
    cb_reserve_back(4,1);
    for (uint32_t start=0;start<4096;start+=MEM_ZEROS_SIZE) {
        const uint32_t left=4096-start;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE),get_write_ptr(4)+start,left<MEM_ZEROS_SIZE?left:MEM_ZEROS_SIZE);
    }
#endif
    noc_async_read_barrier(); cb_push_back(0,1); cb_push_back(1,1);
    cb_wait_front(2,1); cb_wait_front(3,1);
    invalidate_l1_cache();
    const auto* scores=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(2));
    const auto* corrected=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(3));
    uint32_t best[8]={}, keys[8]={};
#ifdef ROUTER_LIVE
    // Fetch four score words before sorting any of them. Keep the
    // original order within the group, including ties at the cutoff.
    const auto consider = [&](uint32_t bits, uint32_t i) {
        const uint32_t sign = 0u - (bits >> 31);
        const uint32_t key = bits ^ (0x80000000u | sign);
        if (key <= keys[7]) return;
#pragma GCC unroll 7
        for (uint32_t j = 7; j > 0; --j) {
            if (key <= keys[j - 1]) {
                keys[j] = key;
                best[j] = i;
                return;
            }
            keys[j] = keys[j - 1];
            best[j] = best[j - 1];
        }
        keys[0] = key;
        best[0] = i;
    };
    for (uint32_t i = 0; i < 128; i += 4) {
        const uint32_t a = corrected[i], b = corrected[i + 1], c = corrected[i + 2], d = corrected[i + 3];
        consider(a, i);
        consider(b, i + 1);
        consider(c, i + 2);
        consider(d, i + 3);
    }
#else
    for (uint32_t i=0;i<128;++i) {
        const uint32_t key=ordered(corrected[i]);
        if (key<=keys[7]) continue;
        uint32_t j=7;
        while (j>0 && key>keys[j-1]) {
            keys[j]=keys[j-1]; best[j]=best[j-1]; --j;
        }
        keys[j]=key; best[j]=i;
    }
#endif
#ifndef ROUTER_ZERO_DMA
    cb_reserve_back(4,1);
#endif
    auto* selected=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(4));
    auto* labels=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(7));
#ifndef ROUTER_ZERO_DMA
    for (uint32_t i=0;i<1024;++i) selected[i]=0;
#endif
    for (uint32_t j=0;j<8;++j) {
        selected[j]=scores[best[j]] & 0xffffc000u;
        labels[j]=best[j];
    }
#ifdef ROUTE_RESULT
    // Mask identifying lane zero of the reduced sum. Words 64..95
    // are outside the eight live scores.
    selected[64] = 0x3f800000u;
#endif
    noc_async_write(get_write_ptr(7), ids.get_noc_addr(0),16);
    cb_push_back(4,1); cb_pop_front(2,1); cb_pop_front(3,1);
    cb_wait_front(6,1);
    noc_async_write(get_read_ptr(6), values.get_noc_addr(0),4096);
    noc_async_write_barrier(); cb_pop_front(6,1);
}
