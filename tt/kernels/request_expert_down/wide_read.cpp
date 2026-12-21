// SPDX-License-Identifier: MIT
// Each of 32 rows can select eight experts. Build one list for each
// distinct expert, then issue a single weight stream for all its users.
#include "api/dataflow/dataflow_api.h"
#ifdef INK_EXPERT_ISSUE
#include "stream.hpp"
#endif

namespace {
constexpr uint32_t requests = get_compile_time_arg_val(0);
constexpr uint32_t lanes = get_compile_time_arg_val(1);
constexpr uint32_t experts = 128, choices = 8, groups = 3;
constexpr uint32_t banks = 8, strip = 3, block = 6;
static_assert(requests > 0 && requests <= 32);
#ifdef SHARED_INPUT
constexpr uint32_t kt = 72;
#else
constexpr uint32_t kt = 36;
#endif
constexpr auto x_args = TensorAccessorArgs<3>();
constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto route_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

// DRAM reads must preserve 64-byte alignment. Row 16 and above occupy
// the spare 32 bytes of each pair. Stage them in a second buffer, then
// move those halves locally, where source and destination need 16 bytes.
inline uint32_t pair_offset(uint32_t r) { return (r & 7u) * 64 + (r & 8u) * 128; }

inline void read_vector(uint32_t r, uint32_t selection, uint32_t slot, uint32_t base, uint32_t scratch) {
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(3 + r), 2048);
#ifdef SHARED_INPUT
    constexpr uint32_t start = 0, offset = 0;
#elif defined(GATE_QUADS)
    // For each input request, the low bit chooses the upper/lower
    // half of the tile. The next bit selects the 32-byte phase.
    const uint32_t start = (r / 4) * kt;
    const uint32_t offset = (r & 1u) * 1024 + selection * 64 + (r & 2u) * 16;
#elif defined(PACKED_ACTIVATIONS)
    const uint32_t start = (r / 2) * kt, offset = (r % 2) * 1024 + selection * 64;
#else
    const uint32_t start = selection * kt, offset = 0;
#endif
#if defined(GATE_QUADS) && !defined(SHARED_INPUT)
    // Fix the down row for each user of this expert. Sending users of
    // odd phase to odd face rows preserves the 64-byte DRAM alignment.
    const uint32_t dst = base + (r & 1u) * 1024 + (r / 4) * 64 + (r & 2u) * 16;
#else
    const uint32_t dst = (slot < 16 ? base : scratch) + pair_offset(slot);
#endif
    for (uint32_t k = 0; k < kt; ++k) {
        const uint64_t addr = x.get_noc_addr(start + k, offset);
        noc_async_read(addr, dst + 2048 * k, 32);
        noc_async_read(addr + 512, dst + 2048 * k + 512, 32);
    }
}

inline void finish_vectors(uint32_t upper, uint32_t base, uint32_t scratch) {
    noc_async_read_barrier();
    if (!upper) return;
    for (uint32_t lane = 0; lane < 16; ++lane) {
        if (!(upper & (1u << lane))) continue;
        for (uint32_t k = 0; k < kt; ++k) {
            const uint32_t offset = k * 2048 + pair_offset(lane);
            const uint64_t dest = get_noc_addr(base + offset + 32);
            noc_async_write(scratch + offset, dest, 32);
            noc_async_write(scratch + offset + 512, dest + 512, 32);
        }
    }
    noc_async_write_barrier();
}
} // namespace

void kernel_main() {
    const uint32_t bank = get_arg_val<uint32_t>(1), lane = get_arg_val<uint32_t>(2);
    const auto weights = TensorAccessor(w_args, get_arg_val<uint32_t>(0), 576);
    cb_reserve_back(3, 1);
    cb_reserve_back(5, 1);
    const uint32_t buf = get_write_ptr(3);
#ifndef WRITER_FEEDS_DOWN
    cb_reserve_back(6, kt);
    const uint32_t staging = get_write_ptr(6);
#endif
#if defined(INK_PLAN_SEND) || defined(INK_PLAN_RECEIVE)
    constexpr auto plan_args=TensorAccessorArgs<route_args.next_compile_time_args_offset()>();
    const auto copies=TensorAccessor(plan_args,get_arg_val<uint32_t>(3+2*requests),2112);
    const auto copy=copies.get_noc_addr((lane*banks+bank)%32);
#endif
#ifdef INK_PLAN_RECEIVE
    const auto expert=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    const auto plan=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(5));
    auto next=plan+experts;
    noc_async_read(copy,buf,512);
    noc_async_read(copy+512,get_write_ptr(5),1600);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t count=plan[0];
#else
    for (uint32_t r = 0; r < requests; ++r) {
        const auto ids = TensorAccessor(route_args, get_arg_val<uint32_t>(3 + requests + r), 16);
        noc_async_read(ids.get_noc_addr(0), buf + 64 * r, 16);
    }
    auto ordinal = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf + requests * 64);
    auto expert = ordinal + experts;
    auto plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(5));
    // Plan words 1..128 are heads. Nodes 1..256 encode request and
    // selection. A zero link terminates the list.
    auto next = plan + experts;
#ifdef INK_FAST_LINKS
    noc_async_read(get_noc_addr(MEM_ZEROS_BASE),buf+requests*64,experts*4);
#else
    for (uint32_t i = 0; i < experts; ++i) ordinal[i] = 0;
#endif
    noc_async_read_barrier();
    invalidate_l1_cache();
#ifdef INK_PANEL_EARLY
    static_assert(lanes==4);
    cb_reserve_back(0,kt);
    const uint32_t base=get_write_ptr(0);
    const auto matrix=TensorAccessor(x_args,get_arg_val<uint32_t>(3),2048);
    for (uint32_t k=0; k<kt; ++k)
        noc_async_read(matrix.get_noc_addr(k),base+2048*k,2048);
#endif
    const auto labels = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf);
    uint32_t count = 0, needed = 0;
    for (uint32_t r = 0; r < requests; ++r) {
#ifdef INK_FAST_LINKS
        // Low eight bits = one-based ordinal. The previous head is one
        // through 256 in the upper bits, so appending takes a single
        // indexed read. A new expert starts with a zero previous head.
        #pragma GCC unroll 8
        for (uint32_t s=0; s<choices; ++s) {
            const uint32_t e=labels[r*32+s];
            const uint32_t prev=ordinal[e], node=r*choices+s+1;
            uint32_t index=prev & 255;
            if (!index) {
                index=++count;
                expert[index-1]=e;
            }
            next[node]=prev>>8;
            ordinal[e]=(node<<8)|index;
            plan[index]=node;
        }
#else
        for (uint32_t s = 0; s < choices; ++s) {
            const uint32_t e = labels[r * 32 + s];
            uint32_t index = ordinal[e];
            if (!index) {
                index = ++count;
                ordinal[e] = index;
                expert[index - 1] = e;
                plan[index] = 0;
            }
            const uint32_t node = r * choices + s + 1;
            next[node] = plan[index];
            plan[index] = node;
#ifdef SHARED_INPUT
#ifdef INK_GATE_JOBS
            if (((index-1)*3)%lanes==lane || ((index-1)*3+1)%lanes==lane || ((index-1)*3+2)%lanes==lane)
                needed |= (1u<<r);
#else
            if ((index - 1) % lanes == lane) needed |= (1u << r);
#endif
#endif
        }
#endif
    }
#endif
#ifdef INK_GATE_JOBS
    // A group of three tiles belongs to exactly one worker per bank.
    // The gate rows are reused across all the worker's experts.
    const uint32_t owned = (3*count + lanes - 1 - lane) / lanes;
#else
    const uint32_t owned = (count + lanes - 1 - lane) / lanes;
#endif
    cb_reserve_back(4, 1);
#ifdef INK_GATE_JOBS
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(4)) = owned;
#else
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(4)) = owned * groups;
#endif
    cb_push_back(4, 1);
#ifndef INK_PLAN_RECEIVE
    plan[0] = count;
#endif
#ifdef INK_PLAN_SEND
    // CB3 and CB5 remain immutable for the rest of this projection.
    noc_async_write(buf+requests*64+experts*4,copy,512);
    noc_async_write(get_write_ptr(5),copy+512,1600);
#endif
    cb_push_back(5, 1);
#ifdef SHARED_INPUT
#ifdef INK_PANEL_EARLY
    noc_async_read_barrier();
    cb_push_back(0,kt);
#else
    if (owned) {
        cb_reserve_back(0, kt);
        const uint32_t base = get_write_ptr(0);
#ifdef ROW_MATRIX
        const auto matrix = TensorAccessor(x_args,get_arg_val<uint32_t>(3),2048);
        for (uint32_t k=0; k<kt; ++k) {
            noc_async_read(matrix.get_noc_addr(k), base+2048*k, 2048);
        }
        noc_async_read_barrier();
#else
        for (uint32_t r = 0; r < requests; ++r) {
            if (needed & (1u << r)) read_vector(r, 0, r, base, staging);
        }
        finish_vectors(needed >> 16, base, staging);
#endif
        cb_push_back(0, kt);
    }
#endif
#endif
#ifdef INK_GATE_JOBS
    for (uint32_t job = lane; job < count*3; job += lanes) {
        const uint32_t i = job/3;
#else
    for (uint32_t i = lane; i < count; i += lanes) {
#endif
#ifdef INK_GATE_JOBS
        {
            const uint32_t group = job%3;
#else
        for (uint32_t group = 0; group < groups; ++group) {
#endif
#if !defined(SHARED_INPUT) && !defined(WRITER_FEEDS_DOWN)
            cb_reserve_back(0, kt);
            if (!group) {
                // For down, compact only the users of this expert. Most
                // experts require no spare rows even with 32 requests.
                const uint32_t base = get_write_ptr(0);
                uint32_t used = 0;
                for (uint32_t node = plan[i + 1]; node; node = next[node]) {
                    read_vector((node-1)/choices, (node-1)%choices, used, base, staging);
                    ++used;
                }
#ifdef GATE_QUADS
                noc_async_read_barrier();
#else
                finish_vectors(used <= 16 ? 0u : (1u << (used - 16)) - 1u, base, staging);
#endif
            }
            cb_push_back(0, kt);
#endif
            const uint32_t start = (expert[i] * groups + group) * kt;
            // Consecutive K stripes for a fixed expert and bank are
            // contiguous in the resident pack. The producer can publish
            // several compute blocks with one barrier. The consumer still
            // multiplies 6x3 tiles at a time in the same order.
#ifdef NUM_BURSTS
            constexpr uint32_t step = block * NUM_BURSTS;
#else
            constexpr uint32_t step = block;
#endif
            static_assert(kt % step == 0);
#ifdef INK_EXPERT_ISSUE
            stream_expert<kt, step/block>(weights, (expert[i]*groups+group)*kt*strip*banks + bank);
#else
            for (uint32_t k = 0; k < kt; k += step) {
                cb_reserve_back(1, step * strip);
                const uint32_t page = (start + k) * strip * banks + bank;
                noc_async_read(weights.get_noc_addr(page), get_write_ptr(1), step * strip * 576);
                noc_async_read_barrier();
                cb_push_back(1, step * strip);
            }
#endif
        }
    }
#ifndef WRITER_FEEDS_DOWN
    cb_push_back(6, kt);
#endif
#ifdef INK_PLAN_SEND
    noc_async_write_barrier();
#endif
    cb_push_back(3, 1);
}
