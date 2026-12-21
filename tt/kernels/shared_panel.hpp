// SPDX-License-Identifier: MIT
#pragma once
// The query or controller panel stays live in CB1 for the entire program.
// Each row worker reads a disjoint slice and distributes it to its peers.
template <uint32_t tiles, uint32_t bytes, class Tensor>
inline void shared_panel(const Tensor& src, uint32_t base) {
    const uint32_t lane = get_arg_val<uint32_t>(base);
    const uint32_t n = get_arg_val<uint32_t>(base + 1);
    const uint32_t lo = tiles * lane / n, hi = tiles * (lane + 1) / n;
    cb_reserve_back(1, tiles);
    const uint32_t ptr = get_write_ptr(1);
    for (uint32_t k = lo; k < hi; ++k)
        noc_async_read(src.get_noc_addr(k), ptr + k * bytes, bytes);
    noc_async_read_barrier();
    if (n > 1) {
        // CB1 starts at the same L1 address on every worker. Writes never
        // overlap between senders. Signal only after the data is visible.
        const uint32_t offset = ptr + lo * bytes;
        for (uint32_t j = 1; j < n; ++j) {
            const uint32_t xy = get_arg_val<uint32_t>(base + 2 + (lane+j)%n);
            noc_async_write(offset, get_noc_addr(xy & 0xffff, xy >> 16, offset), (hi-lo)*bytes);
        }
        noc_async_write_barrier();
        const uint32_t flag = get_semaphore(0);
        auto* local = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag);
        for (uint32_t j = 1; j < n; ++j) {
            const uint32_t xy = get_arg_val<uint32_t>(base + 2 + (lane+j)%n);
            noc_semaphore_inc(get_noc_addr(xy & 0xffff, xy >> 16, flag), 1);
        }
        noc_semaphore_wait(local, n-1);
        noc_semaphore_set(local, 0);
    }
    cb_push_back(1, tiles);
}
