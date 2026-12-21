// SPDX-License-Identifier: MIT
// Pack the per-request controller rows in canonical face order. Duplex
// mode gives the two data movers disjoint sixteen-column strips.
#include "api/dataflow/dataflow_api.h"
#include "../worker_range.hpp"

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr uint32_t cols = get_compile_time_arg_val(1);
    constexpr auto src_args = TensorAccessorArgs<2>();
    constexpr auto out_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    static_assert(rows > 0 && rows <= 32);
    const auto range = InkWorkerRange::current();
    const uint32_t scratch = get_write_ptr(0);
#ifdef GATE_GATHER_BATCH
    // Queue consecutive columns together. They live on different banks.
    // Both movers own disjoint halves of each page until all replies arrive.
    constexpr uint32_t face = 1024 * GATE_GATHER_SIDE;
    uint64_t dest[GATE_GATHER_BATCH];
#endif
    for (uint32_t job = range.first; job < range.stop; ++job) {
#ifdef GATE_GATHER_BATCH
        const uint32_t buf = scratch + (job - range.first) * 4096;
#else
        const uint32_t buf = scratch;
#endif
        const uint32_t col = job % cols;
        const uint32_t base = 3 + (rows+1) * (job / cols);
        const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(base), 4096);
#ifdef GATE_GATHER_SIDE
#ifndef GATE_GATHER_BATCH
        constexpr uint32_t face = 1024 * GATE_GATHER_SIDE;
#endif
        const uint32_t start = get_common_arg_val<uint32_t>(base + 1);
        const auto initial = TensorAccessor(src_args, start, 4096).get_noc_addr(col, face);
        const uint32_t offset = static_cast<uint32_t>(initial) - start;
        // Same column in identically shaped interleaved DRAM tensors, so
        // the bank and packet size are constant over the whole row group.
        noc_async_read_one_packet_set_state(initial, 64);
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t address = get_common_arg_val<uint32_t>(base + 1 + r) + offset;
            const uint32_t lane = 64*r + (rows>16 ? (r/16)*1024 : 0);
            noc_async_read_one_packet_with_state(address, buf + face + lane);
        }
#ifdef GATE_GATHER_BATCH
        dest[job - range.first] = out.get_noc_addr(col, face);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < range.stop - range.first; ++i) {
        const uint32_t buf = scratch + i * 4096;
        const auto dst = dest[i];
#else
        noc_async_read_barrier();
        const auto dst = out.get_noc_addr(col, face);
#endif
        noc_async_write(buf + face, dst, 1024);
        if constexpr (rows>16) noc_async_write(buf + face + 2048, dst + 2048, 1024);
#else
        for (uint32_t r = 0; r < rows; ++r) {
            const auto a = TensorAccessor(src_args, get_common_arg_val<uint32_t>(base + 1 + r), 4096);
            const uint64_t address = a.get_noc_addr(col);
            const uint32_t offset = 64*r + (rows>16 ? (r/16)*1024 : 0);
            noc_async_read(address, buf + offset, 64);
            noc_async_read(address + 1024, buf + 1024 + offset, 64);
        }
        noc_async_read_barrier();
        noc_async_write(buf, out.get_noc_addr(col), rows > 16 ? 4096 : 2048);
#endif
#ifndef GATE_GATHER_BATCH
        noc_async_write_barrier();
#endif
    }
#ifdef GATE_GATHER_BATCH
    noc_async_write_barrier();
#endif
}
