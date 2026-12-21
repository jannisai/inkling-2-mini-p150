// SPDX-License-Identifier: MIT
//
// Define WRITER_INPUT: the activation rows are read by write.cpp, on the other data-movement processor and its
// NoC, while this kernel reads the expert labels and starts the weight bursts behind them. Only for a worker
// whose activation does not change between its tasks (SHARED_INPUT or RESIDENT_SLOT) and one request.
#include "api/dataflow/dataflow_api.h"

#ifdef WRITER_INPUT
#if !(defined(SHARED_INPUT) || defined(RESIDENT_SLOT)) || defined(PAIRED_REQUESTS) || defined(LIVE_COUNT)
#error "selected_mm: the writer reads the activation only when a worker keeps one activation and one request"
#endif
#endif

void kernel_main() {
    constexpr uint32_t kt=get_compile_time_arg_val(0), nt=get_compile_time_arg_val(1);
    constexpr uint32_t strip=get_compile_time_arg_val(2), block=get_compile_time_arg_val(3);
    constexpr uint32_t selected=get_compile_time_arg_val(4), rows=get_compile_time_arg_val(5);
    constexpr auto xa=TensorAccessorArgs<6>();
    constexpr auto wa=TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ia=TensorAccessorArgs<wa.next_compile_time_args_offset()>();
    const auto x=TensorAccessor(xa,get_arg_val<uint32_t>(0),2048);
    const uint32_t weight_bytes = get_tile_size(1);
    const auto weights=TensorAccessor(wa,get_arg_val<uint32_t>(1),weight_bytes);
#if defined(LIVE_COUNT) && !defined(PAIRED_REQUESTS)
    constexpr uint32_t label_bytes=64;
#else
    constexpr uint32_t label_bytes=selected*2;
#endif
    const auto labels=TensorAccessor(ia,get_arg_val<uint32_t>(2),label_bytes);
    const uint32_t start=get_arg_val<uint32_t>(3), stride=get_arg_val<uint32_t>(4), allocated=get_arg_val<uint32_t>(5);
    cb_reserve_back(3,1);
    const uint32_t addr=get_write_ptr(3);
    noc_async_read(labels.get_noc_addr(0),addr,label_bytes);
#ifdef PAIRED_REQUESTS
    const auto second_ids = TensorAccessor(ia, get_arg_val<uint32_t>(7), label_bytes);
    noc_async_read(second_ids.get_noc_addr(0), addr + 64, label_bytes);
#endif
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto* ids=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr);
#ifdef PAIRED_REQUESTS
    static_assert(selected == 8 && rows == 1);
    const auto* second = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr + 64);
    const auto x_b = TensorAccessor(xa, get_arg_val<uint32_t>(6), 2048);
    uint16_t expert[2 * selected], slot_a[2 * selected], slot_b[2 * selected];
    uint32_t unique = selected;
    for (uint32_t i = 0; i < selected; ++i) {
        expert[i] = ids[i];
        slot_a[i] = i;
        slot_b[i] = selected;
    }
    for (uint32_t b = 0; b < selected; ++b) {
        const uint32_t e = second[b];
        uint32_t i = 0;
        while (i < selected && expert[i] != e) ++i;
        if (i == selected) {
            i = unique++;
            expert[i] = e;
            slot_a[i] = selected;
        }
        slot_b[i] = b;
    }
    const uint32_t end = unique * (nt / strip);
#elif defined(LIVE_COUNT)
    const uint32_t end=ids[31]*(nt/strip);
#endif
#ifdef LIVE_COUNT
    const uint32_t tasks=end<=start ? 0 : (end-1-start)/stride+1;
    cb_reserve_back(4,1);cb_reserve_back(5,1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(4))=tasks;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(5))=tasks;
#ifdef PAIRED_REQUESTS
    auto* plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(5));
    plan[1] = unique;
    for (uint32_t i = 0; i < unique; ++i) plan[2 + i] = slot_a[i] | (slot_b[i] << 8);
#endif
    cb_push_back(4,1);cb_push_back(5,1);
#else
    const uint32_t tasks=allocated;
#endif
#ifdef PAIR_DOWN_REUSE
    uint32_t retained_a = selected, retained_b = selected;
#endif
    for (uint32_t task=0;task<tasks;++task) {
        const uint32_t job=start+task*stride;
#ifdef GROUPED_BANKS
#ifdef PAIRED_REQUESTS
        const uint32_t slots = unique;
#else
        constexpr uint32_t slots = selected;
#endif
        const uint32_t bank = job % GROUPED_BANKS;
#ifdef PAIR_DOWN_REUSE
        // Give each bank worker successive columns for its slot. The final partial set
        // still spreads all remaining tile jobs over the workers on that bank.
        const uint32_t lanes = stride / GROUPED_BANKS, groups = nt / (strip * GROUPED_BANKS);
        const uint32_t rank = job / GROUPED_BANKS, base = (rank / (lanes * groups)) * lanes;
        const uint32_t within = rank % (lanes * groups);
        const uint32_t active = slots - base < lanes ? slots - base : lanes;
        const uint32_t slot = base + within % active, group = within / active;
#else
        const uint32_t slot=(job/GROUPED_BANKS)%slots, group=job/(slots*GROUPED_BANKS);
#endif
        const uint32_t col=group*strip*GROUPED_BANKS+bank;
#else
        const uint32_t slot=job/(nt/strip), col=(job%(nt/strip))*strip;
#endif
#ifdef PAIRED_REQUESTS
        const uint32_t e = expert[slot];
#else
        const uint32_t e=ids[slot];
#endif
#ifdef WRITER_INPUT
        if (false) {
#elif defined(SHARED_INPUT) || defined(RESIDENT_SLOT)
        if (task==0) {
#else
        {
#endif
#ifdef SHARED_INPUT
            constexpr uint32_t xbase=0;
#else
#ifdef PAIRED_REQUESTS
            // An absent member gets a valid dummy row. Only participating rows are written out.
            const uint32_t xbase = slot_a[slot] == selected ? 0 : slot_a[slot] * kt;
#else
            const uint32_t xbase=slot*kt;
#endif
#endif
            cb_reserve_back(0,kt);const uint32_t dest=get_write_ptr(0);
            constexpr uint32_t bytes=((rows+1)/2)*64;
            for (uint32_t j=0;j<kt;++j) {
#ifdef PAIR_DOWN_REUSE
                if (task == 0 || (slot_a[slot] != selected && retained_a != slot_a[slot])) {
#endif
                noc_async_read(x.get_noc_addr(xbase+j),dest+j*2048,bytes);
                noc_async_read(x.get_noc_addr(xbase+j,512),dest+j*2048+512,bytes);
#ifdef PAIR_DOWN_REUSE
                }
#endif
#ifdef PAIRED_REQUESTS
#ifdef SHARED_INPUT
                constexpr uint32_t b_base = 0;
#else
                const uint32_t b_base = slot_b[slot] == selected ? 0 : slot_b[slot] * kt;
#endif
                // Row two keeps both 32-byte BF16 face loads on 64-byte-aligned addresses.
#ifdef PAIR_DOWN_REUSE
                if (task == 0 || (slot_b[slot] != selected && retained_b != slot_b[slot])) {
#endif
                noc_async_read(x_b.get_noc_addr(b_base+j),dest+j*2048+64,bytes);
                noc_async_read(x_b.get_noc_addr(b_base+j,512),dest+j*2048+576,bytes);
#ifdef PAIR_DOWN_REUSE
                }
#endif
#endif
            }
#ifdef PAIR_DOWN_REUSE
            // CB 0 holds exactly kt pages. Each reserve of the whole CB wraps to the
            // same tile addresses after the previous math consumer has popped it.
            if (slot_a[slot] != selected) retained_a = slot_a[slot];
            if (slot_b[slot] != selected) retained_b = slot_b[slot];
#endif
            noc_async_read_barrier();cb_push_back(0,kt);
        }
        for (uint32_t k=0;k<kt;k+=block) {
            cb_reserve_back(1,block*strip);const uint32_t dest=get_write_ptr(1);
#ifdef BANK_BURST
            const uint32_t tile=((e*(nt/(BANK_BURST*strip))+col/(BANK_BURST*strip))*kt+k)*(BANK_BURST*strip)+col%BANK_BURST;
            noc_async_read(weights.get_noc_addr(tile),dest,block*strip*weight_bytes);
#else
            for (uint32_t u=0;u<block;++u)
                for (uint32_t j=0;j<strip;++j)
                    noc_async_read(weights.get_noc_addr((e*kt+k+u)*nt+col+j),dest+(u*strip+j)*weight_bytes,weight_bytes);
#endif
            noc_async_read_barrier();cb_push_back(1,block*strip);
        }
    }
    cb_push_back(3,1);
}
