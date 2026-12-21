// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
#ifdef INK_EXPERT_ISSUE
#include "stream.hpp"
#endif

// Request r's row in a packed activation tile: the even rows of faces 0 and 1 for the first eight requests, of faces
// 2 and 3 for the next eight (each read brings the source tile's row 0 and its padding row 1).
static inline uint32_t request_row(uint32_t r) { return r < 8 ? r * 64 : 1024 + (r - 8) * 64; }

void kernel_main() {
    constexpr uint32_t requests = get_compile_time_arg_val(0), lanes = get_compile_time_arg_val(1);
    constexpr bool merge = get_compile_time_arg_val(2) != 0;
    static_assert(requests >= 1 && requests <= 16, "one packed tile holds at most 16 requests");
    constexpr uint32_t banks = 8, selected = 8, strip = 3, groups = 3, block = 6;
#ifdef SHARED_INPUT
    constexpr uint32_t kt = 72;
#else
    constexpr uint32_t kt = 36;
#endif
    constexpr auto xa = TensorAccessorArgs<3>();
    constexpr auto wa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ia = TensorAccessorArgs<wa.next_compile_time_args_offset()>();
    auto weights = TensorAccessor(wa, get_arg_val<uint32_t>(0), 576);
    const uint32_t bank = get_arg_val<uint32_t>(1), lane = get_arg_val<uint32_t>(2);

    cb_reserve_back(3, 1);
    const uint32_t scratch = get_write_ptr(3);
    for (uint32_t r = 0; r < requests; ++r) {
        auto labels = TensorAccessor(ia, get_arg_val<uint32_t>(3 + requests + r), 16);
        noc_async_read(labels.get_noc_addr(0), scratch + 64 * r, 16);
    }
#ifdef ROUTE_TABLE_DMA
    // Clear one byte per expert while the IDs travel. No padded row
    // of labels aliases this 128-byte lookup table.
    noc_async_read(get_noc_addr(MEM_ZEROS_BASE), scratch + requests * 64, 128);
#endif
    noc_async_read_barrier();
    invalidate_l1_cache();
    auto labels = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);
    auto ordinal = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(scratch + requests * 64);
    auto expert = ordinal + 128;
    // Which requests use an expert and at which of their eight selections: four bits a request (16 requests).
    auto members = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(scratch + requests * 64 + 128 + requests * selected);
#ifndef ROUTE_TABLE_DMA
    if constexpr (merge) {
        for (uint32_t e = 0; e < 128; ++e) ordinal[e] = 0;
    }
#endif
    uint32_t count = 0;
    for (uint32_t r = 0; r < requests; ++r) {
        for (uint32_t s = 0; s < selected; ++s) {
            const uint32_t e = labels[r * 32 + s];
            uint32_t index = count;
            if constexpr (merge) {
                const uint32_t seen = ordinal[e];
                if (seen != 0) index = seen - 1;
                else ordinal[e] = count + 1;
            }
            if (index == count) {
                expert[count] = e;
                members[count] = 0;
                ++count;
            }
            members[index] = members[index] | (uint64_t(s + 1) << (4 * r));
        }
    }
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
    cb_reserve_back(5, 1);
    auto plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(5));
    plan[0] = count;
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t present = members[i];
        plan[1 + 2 * i] = uint32_t(present);
        plan[2 + 2 * i] = uint32_t(present >> 32);
    }
    cb_push_back(5, 1);

#if defined(SHARED_INPUT) && !defined(GATE_INPUT_WRITER)
    if (owned != 0) {
        // For gate/up a request has exactly one hidden vector. Read only the
        // request rows needed by the experts assigned to this bank worker;
        // retain that tile row across every expert and all output strips.
        uint64_t needed = 0;
#ifdef INK_GATE_JOBS
        for (uint32_t j=lane;j<3*count;j+=lanes) needed |= members[j/3];
#else
        for (uint32_t i = lane; i < count; i += lanes) needed |= members[i];
#endif
        cb_reserve_back(0, kt);
        const uint32_t base = get_write_ptr(0);
#ifdef ROW_MATRIX
        const auto matrix = TensorAccessor(xa,get_arg_val<uint32_t>(3),2048);
        for (uint32_t k=0; k<kt; ++k) {
            noc_async_read(matrix.get_noc_addr(k), base+2048*k, 2048);
        }
        noc_async_read_barrier();
#else
        for (uint32_t r = 0; r < requests; ++r) {
            if (((needed >> (4 * r)) & 15) == 0) continue;
            auto x = TensorAccessor(xa, get_arg_val<uint32_t>(3 + r), 2048);
            for (uint32_t k = 0; k < kt; ++k) {
                const uint32_t dest = base + k * 2048 + request_row(r);
                noc_async_read(x.get_noc_addr(k), dest, 64);
                noc_async_read(x.get_noc_addr(k,512), dest + 512, 64);
            }
        }
        noc_async_read_barrier();
#endif
        cb_push_back(0, kt);
    }
#endif
#ifdef INK_GATE_JOBS
    for (uint32_t job = lane; job < count*3; job += lanes) {
        const uint32_t i = job/3;
#else
    for (uint32_t i = lane; i < count; i += lanes) {
#endif
#ifndef SHARED_INPUT
        const uint64_t present = members[i];
#endif
#ifdef INK_GATE_JOBS
        {
            const uint32_t group = job%3;
#else
        for (uint32_t group = 0; group < groups; ++group) {
#endif
#ifndef SHARED_INPUT
            // The complete CB is exactly one K row. After the consumer pops it
            // the next reserve maps to the same tiles, retaining every active row.
            cb_reserve_back(0, kt);
            if (group == 0) {
                const uint32_t base = get_write_ptr(0);
                for (uint32_t r = 0; r < requests; ++r) {
                    const uint32_t code = (present >> (4 * r)) & 15;
                    if (code == 0) continue;
                    auto x = TensorAccessor(xa, get_arg_val<uint32_t>(3 + r), 2048);
#ifdef PACKED_ACTIVATIONS
                    const uint32_t rowbase = (r / 2) * kt;
                    const uint32_t offset = (r % 2) * 1024 + (code - 1) * 64;
#else
                    const uint32_t rowbase = (code - 1) * kt;
                    constexpr uint32_t offset = 0;
#endif
                    for (uint32_t k = 0; k < kt; ++k) {
                        const uint32_t dest = base + k * 2048 + request_row(r);
                        noc_async_read(x.get_noc_addr(rowbase + k, offset), dest, 64);
                        noc_async_read(x.get_noc_addr(rowbase + k, offset + 512), dest + 512, 64);
                    }
                }
                noc_async_read_barrier();
            }
            cb_push_back(0, kt);
#endif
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
                const uint32_t tile = ((expert[i] * groups + group) * kt + k) * strip * banks + bank;
                noc_async_read(weights.get_noc_addr(tile), get_write_ptr(1), step * strip * 576);
                noc_async_read_barrier();
                cb_push_back(1, step * strip);
            }
#endif
        }
    }
    cb_push_back(3, 1);
}
