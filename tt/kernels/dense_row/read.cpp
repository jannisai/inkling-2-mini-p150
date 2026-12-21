// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t kt = get_compile_time_arg_val(0), nt = get_compile_time_arg_val(1);
    constexpr uint32_t strip = get_compile_time_arg_val(2), block = get_compile_time_arg_val(3);
    constexpr uint32_t banks = get_compile_time_arg_val(4);
    constexpr auto args = TensorAccessorArgs<5>();
    // The weight buffer's own format sets the tile size in bytes (BF16, BFP8 or BFP4 tiles).
    const uint32_t tile_bytes = get_tile_size(1);
    const auto weight = TensorAccessor(args, get_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t col = get_arg_val<uint32_t>(1), live = get_arg_val<uint32_t>(2);
#ifdef STAMPS
    // Optional kernel instrumentation: wall-clock cycles at kernel start, first block handed to the
    // multiply, last block handed over. One 64-byte record per kernel in a uint32 row-major tensor.
    constexpr auto sa = TensorAccessorArgs<args.next_compile_time_args_offset()>();
    const auto stamps = TensorAccessor(sa, get_arg_val<uint32_t>(4), 64);
    uint32_t stamp[3] = {get_timestamp_32b(), 0, 0};
#define STAMP_FIRST(first) if (first) { stamp[1] = get_timestamp_32b(); }
#else
#define STAMP_FIRST(first)
#endif
#if defined(PACKED_STRIPS) && defined(AHEAD)
    // The worker's whole stream fits its buffer (the launcher only sets AHEAD then). The strip's tiles of one K
    // row are one packet, sent on a request channel this kernel sets itself instead of inheriting one. AHEAD
    // blocks of K rows are on their way at any time, each block under its own transaction id, so the DRAM bank
    // always holds this worker's next requests while the multiply takes the block that has just landed.
    constexpr uint32_t ahead = AHEAD, ids = 15;                 // 1 <= AHEAD <= 15; id 0 stays the default
    const uint32_t blocks = kt / block, row_bytes = strip * tile_bytes;
    const uint64_t first = weight.get_noc_addr((col / (strip * banks)) * kt * strip * banks + col % banks);
    cb_reserve_back(1, kt * strip);
    const uint32_t buffer = get_write_ptr(1);
    noc_async_read_one_packet_set_state<true>(first, row_bytes, get_arg_val<uint32_t>(3));
    auto request = [&](uint32_t b) {
        noc_async_read_set_trid(1 + b % ids);
        for (uint32_t k = b * block; k < (b + 1) * block; ++k) {
            noc_async_read_one_packet_with_state_with_trid(
                static_cast<uint32_t>(first), k * row_bytes, buffer + k * row_bytes, 1 + b % ids);
        }
    };
    for (uint32_t b = 0; b < blocks && b < ahead; ++b) {
        request(b);
    }
    for (uint32_t b = 0; b < blocks; ++b) {
        noc_async_read_barrier_with_trid(1 + b % ids);
        cb_push_back(1, block * strip);
        STAMP_FIRST(b == 0)
        if (b + ahead < blocks) {
            request(b + ahead);
        }
    }
    noc_async_read_set_trid(0);
    (void)live;
    (void)nt;
#else
#ifdef LOCAL_PREFIX
    constexpr uint32_t start = LOCAL_PREFIX;
    static_assert(kt == 72 && strip == 4 && start <= kt && start % block == 0);
    if constexpr (start > 0) {
        cb_reserve_back(1, start * strip);
        // Completed on this core in an earlier program, within the same trace.
        cb_push_back(1, start * strip);
    }
#else
    constexpr uint32_t start = 0;
#endif
    for (uint32_t k = start; k < kt; k += block) {
        cb_reserve_back(1, block * strip);
        const uint32_t buffer = get_write_ptr(1);
#ifdef PACKED_STRIPS
        const uint32_t group = col / (strip * banks), bank = col % banks;
        const uint32_t tile = ((group * kt + k) * strip) * banks + bank;
        noc_async_read(weight.get_noc_addr(tile), buffer, block * strip * tile_bytes);
#else
        for (uint32_t j = 0; j < block; ++j) {
            const uint32_t dst = buffer + j * strip * tile_bytes;
            noc_async_read(weight.get_noc_addr((k+j)*nt + col), dst, live * tile_bytes);
            // The final partial strip may have fewer columns. Fill unused FPU input
            // tiles without reading a bank past the end of the weight allocation.
            for (uint32_t byte = live * tile_bytes; byte < strip * tile_bytes; byte += MEM_ZEROS_SIZE) {
                uint32_t left = strip * tile_bytes - byte;
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst+byte,
                               left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
            }
        }
#endif
        noc_async_read_barrier();
        cb_push_back(1, block * strip);
        STAMP_FIRST(k == 0)
    }
#endif
#ifdef STAMPS
    stamp[2] = get_timestamp_32b();
    cb_reserve_back(4, 1);
    auto* record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(4));
    for (uint32_t i = 0; i < 16; ++i) {
        record[i] = i < 3 ? stamp[i] : 0;
    }
    noc_async_write(get_write_ptr(4), stamps.get_noc_addr(get_arg_val<uint32_t>(5)), 64);
    noc_async_write_barrier();
#endif
}
