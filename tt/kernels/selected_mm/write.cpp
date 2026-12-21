// SPDX-License-Identifier: MIT
//
// Define WRITER_INPUT: this kernel reads the worker's activation rows before its first output tile is packed (it
// would wait until then), so read.cpp can ask for the weights as soon as it has the expert labels.
// Compile-time args behind the output's accessor: K tiles, activation rows, the activation's accessor.
// Runtime arg 4: the activation's address.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t strip=get_compile_time_arg_val(0);
    constexpr auto oa=TensorAccessorArgs<3>();
    const auto out=TensorAccessor(oa,get_arg_val<uint32_t>(0),2048);
    const uint32_t start=get_arg_val<uint32_t>(1),stride=get_arg_val<uint32_t>(2),allocated=get_arg_val<uint32_t>(3);
#ifdef WRITER_INPUT
    {
        constexpr uint32_t more=oa.next_compile_time_args_offset();
        constexpr uint32_t kt=get_compile_time_arg_val(more), rows=get_compile_time_arg_val(more+1);
        constexpr auto xa=TensorAccessorArgs<more+2>();
        const auto x=TensorAccessor(xa,get_arg_val<uint32_t>(4),2048);
#ifdef SHARED_INPUT
        constexpr uint32_t xbase=0;
#else
        // RESIDENT_SLOT: every task of this worker belongs to the slot of its first job (read.cpp).
        const uint32_t xbase=((start/GROUPED_BANKS)%get_compile_time_arg_val(2))*kt;
#endif
        constexpr uint32_t bytes=((rows+1)/2)*64;
        if (allocated) {
            cb_reserve_back(0,kt);const uint32_t dest=get_write_ptr(0);
            for (uint32_t j=0;j<kt;++j) {
                noc_async_read(x.get_noc_addr(xbase+j),dest+j*2048,bytes);
                noc_async_read(x.get_noc_addr(xbase+j,512),dest+j*2048+512,bytes);
            }
            noc_async_read_barrier();cb_push_back(0,kt);
        }
    }
#endif
#ifdef LIVE_COUNT
    cb_wait_front(5,1); invalidate_l1_cache();
    const uint32_t tasks=*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(5));
#ifdef PAIRED_REQUESTS
    const auto* plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(5));
    const uint32_t slots = plan[1];
    const auto out_b = TensorAccessor(oa, get_arg_val<uint32_t>(4), 2048);
#else
    cb_pop_front(5,1);
#endif
#else
    const uint32_t tasks=allocated;
#endif
    for (uint32_t i=0;i<tasks;++i) {
        const uint32_t job=start+i*stride;
        cb_wait_front(2,strip);const uint32_t src=get_read_ptr(2);
        for (uint32_t j=0;j<strip;++j) {
#ifdef GROUPED_BANKS
            constexpr uint32_t nt=get_compile_time_arg_val(1), selected=get_compile_time_arg_val(2);
#ifndef PAIRED_REQUESTS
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
            const uint32_t col=bank+(group*strip+j)*GROUPED_BANKS;
            const uint32_t output_tile=slot*nt+col;
#else
            const uint32_t output_tile=job*strip+j;
#endif
#ifdef PAIRED_REQUESTS
            const uint32_t map = plan[2 + slot];
            const uint32_t a = map & 255u, b = map >> 8;
            if (a < selected) {
                noc_async_write(src+2048*j, out.get_noc_addr(a*nt+col), 32);
                noc_async_write(src+2048*j+512, out.get_noc_addr(a*nt+col,512), 32);
            }
            if (b < selected) {
                noc_async_write(src+2048*j+64, out_b.get_noc_addr(b*nt+col), 32);
                noc_async_write(src+2048*j+576, out_b.get_noc_addr(b*nt+col,512), 32);
            }
#else
            noc_async_write(src+2048*j,out.get_noc_addr(output_tile),2048);
#endif
        }
        noc_async_write_barrier();cb_pop_front(2,strip);
    }
#ifdef PAIRED_REQUESTS
    cb_pop_front(5,1);
#endif
}
