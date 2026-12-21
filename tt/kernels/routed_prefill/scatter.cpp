// SPDX-License-Identifier: MIT
// The forward map assigns every (token, rank) a distinct expert row. Partition
// it once. Scatter each row's source to the L1 of its unique page owner.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t TOKENS = get_compile_time_arg_val(0);
constexpr uint32_t GROUPS = get_compile_time_arg_val(1);
constexpr uint32_t WORKERS = get_compile_time_arg_val(2);
constexpr uint32_t PAGES = (GROUPS + WORKERS - 1) / WORKERS;
constexpr auto src_args = TensorAccessorArgs<3>();
constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

inline uint64_t remote(uint32_t worker, uint32_t offset) {
    const uint32_t xy = get_arg_val<uint32_t>(3 + worker);
    return get_noc_addr(xy & 255, xy >> 8, offset);
}

// Each rendezvous has its own counter. The root releases the other workers
// only after all writers have reached the fence. No counter is reused.
inline void meet(uint32_t self, uint32_t sem_id) {
    const uint32_t addr = get_semaphore(sem_id);
    auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    if (self) {
        noc_semaphore_inc(remote(0, addr), 1);
        noc_semaphore_wait(flag, 1);
    } else {
        noc_semaphore_wait(flag, WORKERS - 1);
        for (uint32_t w = 1; w < WORKERS; ++w) noc_semaphore_inc(remote(w, addr), 1);
    }
}
}  // namespace

void kernel_main() {
    const auto positions = TensorAccessor(src_args, get_arg_val<uint32_t>(0), 256);
    const auto inverse = TensorAccessor(dst_args, get_arg_val<uint32_t>(1), 128);
    const uint32_t worker = get_arg_val<uint32_t>(2);
    const uint32_t input = get_write_ptr(0), output = get_write_ptr(1), send = get_write_ptr(2);
    const uint32_t begin = (TOKENS/8) * worker / WORKERS;
    const uint32_t stop = (TOKENS/8) * (worker+1) / WORKERS;
    for (uint32_t i=begin; i<stop; ++i) noc_async_read(positions.get_noc_addr(i), input+(i-begin)*256, 256);
    auto* local = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(output);
    for (uint32_t i=0; i<PAGES*32; ++i) local[i] = TOKENS;
    noc_async_read_barrier();
    invalidate_l1_cache();
    meet(worker, 0);
    const auto* rows = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(input);
    for (uint32_t i=0; i<(stop-begin)*64; ++i) {
        const uint32_t pos = rows[i];
        if (pos >= GROUPS*32) continue;
        const uint32_t w = pos / (32 * PAGES);
        const uint32_t r = pos % (32 * PAGES);
        const uint32_t token = begin * 8 + i / 8;
        if (w == worker) {
            local[r] = token;
        } else {
            // Every outstanding write has a unique source, aligned like its destination.
            const uint32_t from = send + 64*i + 4*(r & 15);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(from) = token;
            noc_async_write(from, remote(w, output + 4*r), 4);
        }
    }
    noc_async_write_barrier();
    meet(worker, 1);
    for (uint32_t i=0; i<PAGES && worker*PAGES+i<GROUPS; ++i) {
        noc_async_write(output + i*128, inverse.get_noc_addr(worker*PAGES+i), 128);
    }
    noc_async_write_barrier();
}
