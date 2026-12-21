// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

// Request r's row in the packed output tile (read.cpp places the inputs the same way).
static inline uint32_t request_row(uint32_t r) { return r < 8 ? r * 64 : 1024 + (r - 8) * 64; }

void kernel_main() {
    constexpr uint32_t requests = get_compile_time_arg_val(0), lanes = get_compile_time_arg_val(1);
    constexpr uint32_t banks = 8, strip = 3, groups = 3, nt = 72;
#ifdef LIVE_PANEL_M
    constexpr uint32_t tile_size = LIVE_PANEL_M * 64;
    constexpr uint32_t right_face = LIVE_PANEL_M * 32;
#else
    constexpr uint32_t tile_size = 2048, right_face = 512;
#endif
    constexpr auto oa = TensorAccessorArgs<2>();
    const uint32_t bank = get_arg_val<uint32_t>(0), lane = get_arg_val<uint32_t>(1);
#ifdef GATE_INPUT_WRITER
    // Overlap the shared activation with ID merging and the first
    // weight reads on the other NoC. The FPU consumes CB0 only once.
    static_assert(lanes <= 8);
    constexpr auto xa = TensorAccessorArgs<oa.next_compile_time_args_offset()>();
    constexpr uint32_t first = 2 + GATE_INPUT_WRITER, kt = 72;
    cb_reserve_back(0, kt);
    const uint32_t base = get_write_ptr(0);
    const auto x = TensorAccessor(xa, get_arg_val<uint32_t>(first), 2048);
    for (uint32_t k = 0; k < kt; ++k) {
#ifdef LIVE_PANEL_M
        constexpr uint32_t face = LIVE_PANEL_M * 32;
        static_assert(2 * requests <= LIVE_PANEL_M);
        const uint64_t page = x.get_noc_addr(k);
        noc_async_read(page, base + k * 2 * face, face);
        noc_async_read(page + 512, base + k * 2 * face + face, face);
#else
        noc_async_read(x.get_noc_addr(k), base + k * 2048, 2048);
#endif
    }
    noc_async_read_barrier();
    cb_push_back(0, kt);
#endif
    cb_wait_front(5, 1);
    invalidate_l1_cache();
    auto plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(5));
    const uint32_t count = plan[0];
#ifdef INK_GATE_JOBS
    for (uint32_t job = lane; job < count*3; job += lanes) {
        const uint32_t i = job/3;
#else
    for (uint32_t i = lane; i < count; i += lanes) {
#endif
        const uint64_t present = uint64_t(plan[1 + 2 * i]) | (uint64_t(plan[2 + 2 * i]) << 32);
#ifdef INK_GATE_JOBS
        {
            const uint32_t group = job%3;
#else
        for (uint32_t group = 0; group < groups; ++group) {
#endif
            cb_wait_front(2, strip);
            const uint32_t data = get_read_ptr(2);
            for (uint32_t r = 0; r < requests; ++r) {
                const uint32_t code = (present >> (4 * r)) & 15;
                if (code == 0) continue;
#ifdef GATE_PAIRS
                auto out = TensorAccessor(oa, get_arg_val<uint32_t>(2), 2048);
#else
                auto out = TensorAccessor(oa, get_arg_val<uint32_t>(2 + r), 2048);
#endif
                const uint32_t selection = code - 1;
                for (uint32_t j = 0; j < strip; ++j) {
                    const uint32_t row = data + j * tile_size + request_row(r);
                    const uint32_t col = (group * 3 + j) * 8 + bank;
#ifdef GATE_PAIRS
                    const uint64_t dest = out.get_noc_addr((r >> 1)*72 + col, (r & 1)*1024 + selection*64);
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
                    noc_async_write(row + right_face, dest + gap, 32);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(2, strip);
        }
    }
    cb_pop_front(5, 1);
}
