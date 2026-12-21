// SPDX-License-Identifier: MIT
// Scatter just the live rows in each expert's membership list.
#include "api/dataflow/dataflow_api.h"

#ifdef WRITER_FEEDS_DOWN
namespace {
constexpr uint32_t requests = get_compile_time_arg_val(0);
constexpr uint32_t kt = 36;
constexpr auto oa = TensorAccessorArgs<2>();
constexpr auto xa = TensorAccessorArgs<oa.next_compile_time_args_offset()>();
using Plan = volatile tt_l1_ptr uint32_t*;

inline uint32_t offset_for(uint32_t j) {
    return (j & 7) * 64 + (j & 8) * 128;
}

// Start gathering the rows for the next expert on the opposite NoC from
// the weight reads. CB0 holds the current bank and the next, in that order.
inline uint32_t gather(Plan plan, uint32_t i, uint32_t stage) {
    const auto x = TensorAccessor(xa, get_arg_val<uint32_t>(2 + requests), 2048);
    cb_reserve_back(0, kt);
    const uint32_t base = get_write_ptr(0);
    uint32_t users = 0;
    for (uint32_t node = plan[i + 1]; node; node = plan[128 + node]) {
        const uint32_t row = (node - 1) >> 3, choice = (node - 1) & 7;
#ifdef GATE_QUADS
        // The two low request bits select the face half and the 32-byte phase.
        // Match the packed input phase in CB0. Each member of the same expert
        // has one row in the result and the existing writer uses the same map.
        const uint32_t start = (row / 4) * kt;
        const uint32_t phase = (row & 1u) * 1024 + (row & 2u) * 16;
        const uint32_t offset = phase + choice * 64;
        const uint32_t dst = base + phase + (row / 4) * 64;
#else
        const uint32_t start = (row >> 1) * kt, offset = (row & 1) * 1024 + choice * 64;
        const uint32_t dst = (users < 16 ? base : stage) + offset_for(users);
#endif
        ++users;
        for (uint32_t k = 0; k < kt; ++k) {
            const uint64_t addr = x.get_noc_addr(start + k, offset);
            noc_async_read(addr, dst + k * 2048, 32);
            noc_async_read(addr + 512, dst + k * 2048 + 512, 32);
        }
    }
    return users;
}

inline void publish(uint32_t users, uint32_t stage) {
    noc_async_read_barrier();
#ifndef GATE_QUADS
    if (users > 16) {
        // The second user in a pair has odd alignment in L1. Use a
        // local copy for those lanes after the aligned DRAM transfers.
        const uint32_t base = get_write_ptr(0);
        for (uint32_t j = 16; j < users; ++j) {
            for (uint32_t k = 0; k < kt; ++k) {
                const uint32_t off = offset_for(j) + k * 2048;
                const uint64_t dst = get_noc_addr(base + off + 32);
                noc_async_write(stage + off, dst, 32);
                noc_async_write(stage + off + 512, dst + 512, 32);
            }
        }
        noc_async_write_barrier();
    }
#endif
    cb_push_back(0, kt);
}
}
#endif

void kernel_main() {
    constexpr uint32_t lanes = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();
    const uint32_t bank = get_arg_val<uint32_t>(0), lane = get_arg_val<uint32_t>(1);
    cb_wait_front(5, 1);
    invalidate_l1_cache();
    const auto plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(5));
    const uint32_t count = plan[0];
#ifdef WRITER_FEEDS_DOWN
    cb_reserve_back(6, kt);
    const uint32_t stage = get_write_ptr(6);
    if (lane < count) publish(gather(plan, lane, stage), stage);
#endif
#ifdef INK_GATE_JOBS
    for (uint32_t job = lane; job < count*3; job += lanes) {
        const uint32_t i = job/3;
#else
    for (uint32_t i = lane; i < count; i += lanes) {
#endif
#ifdef WRITER_FEEDS_DOWN
        const uint32_t users = i + lanes < count ? gather(plan, i + lanes, stage) : 0;
#endif
#ifdef INK_GATE_JOBS
        {
            const uint32_t group = job%3;
#else
        for (uint32_t group = 0; group < 3; ++group) {
#endif
            cb_wait_front(2, 3);
            const uint32_t data = get_read_ptr(2);
#if !defined(SHARED_INPUT) && !defined(GATE_QUADS)
            uint32_t used = 0;
#endif
            for (uint32_t node = plan[i + 1]; node; node = plan[128 + node]) {
                const uint32_t r = (node - 1) / 8, selection = (node - 1) % 8;
#ifdef SHARED_INPUT
                const uint32_t index = r;
#elif defined(GATE_QUADS)
                // Same 32 physical rows as the value reader above, permuted
                // to put requests without a 32-byte phase in even rows.
                const uint32_t index = (r / 4) + (r & 1u) * 8 + (r & 2u) * 8;
#else
                const uint32_t index = used++;
#endif
                const uint32_t offset = (index & 7u) * 64 + (index & 8u) * 128 + (index >> 4) * 32;
#ifdef GATE_PAIRS
                const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2), 2048);
#else
                const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2 + r), 2048);
#endif
                for (uint32_t j = 0; j < 3; ++j) {
                    const uint32_t row = data + j * 2048 + offset;
                    const uint32_t col = (group * 3 + j) * 8 + bank;
#ifdef GATE_PAIRS
#ifdef GATE_QUADS
                    const uint64_t dest = out.get_noc_addr((r / 4)*72 + col,
                                                           (r & 1u)*1024 + selection*64 + (r & 2u)*16);
#else
                    const uint64_t dest = out.get_noc_addr((r >> 1)*72 + col, (r & 1)*1024 + selection*64);
#endif
                    constexpr uint32_t gap = 512;
#elif defined(SUM_STRIPS)
                    const uint64_t dest = out.get_noc_addr((col >> 2)*2 + (selection >> 2),
                                                         (selection & 3)*512 + (col & 3)*128);
                    constexpr uint32_t gap = 64;
#else
                    const uint64_t dest = out.get_noc_addr(selection*72 + col);
                    constexpr uint32_t gap = 512;
#endif
                    noc_async_write(row, dest, 32);
                    noc_async_write(row + 512, dest + gap, 32);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(2, 3);
#ifdef WRITER_FEEDS_DOWN
            if (group == 0 && users) publish(users, stage);
#endif
        }
    }
#ifdef WRITER_FEEDS_DOWN
    cb_push_back(6, kt);
#endif
    cb_pop_front(5, 1);
}
