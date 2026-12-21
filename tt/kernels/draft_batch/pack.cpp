// SPDX-License-Identifier: MIT
// Small BF16 row permutations for DSpark. Build eight rows per slot, select
// rows 1..K in prediction order, or strip the attention's padding rows.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t B = get_compile_time_arg_val(0);
constexpr uint32_t OP = get_compile_time_arg_val(1); // 0 anchors, 1/2 predicted rows, 3 attention
constexpr uint32_t WORKERS = get_compile_time_arg_val(2);
constexpr uint32_t ROWS = (OP == 1 || OP == 2) ? OP * B : 8 * B;
constexpr uint32_t GROUPS = (ROWS + 31) / 32;
constexpr uint32_t HEADS = OP >= 3 ? 24 : 1;
constexpr uint32_t COLS = OP >= 3 ? 4 : 72;
constexpr auto a = TensorAccessorArgs<3>();
inline uint32_t face(uint32_t r) { return (r & 16) * 64 + (r & 15) * 32; }
}  // namespace

void kernel_main() {
    const auto src = TensorAccessor(a, get_arg_val<uint32_t>(1), 2048);
    const auto mask = TensorAccessor(a, get_arg_val<uint32_t>(2), 2048);
    const auto out = TensorAccessor(a, get_arg_val<uint32_t>(3), 2048);
    const uint32_t tile = get_write_ptr(0);
    for (uint32_t job = get_arg_val<uint32_t>(0); job < HEADS * COLS * GROUPS; job += WORKERS) {
        const uint32_t c = job % COLS, t = (job / COLS) % GROUPS, h = job / (COLS * GROUPS);
        if constexpr (OP == 0) {
            // mask_embed is repeated. A single row can fill all nonanchor positions.
            noc_async_read(mask.get_noc_addr(c), tile + 2048, 2048);
        }
        for (uint32_t j = 0; j < 32; ++j) {
            const uint32_t row = t * 32 + j;
            if constexpr (OP == 0) {
                if (row % 8) continue;
            }
            const uint32_t i = row < ROWS ? row : (OP >= 3 ? j % 8 : 0);
            uint32_t source, r;
            if constexpr (OP == 0) {
                r = i / 8;
                source = c;
            } else if constexpr (OP >= 3) {
                r = i % 8 + (OP == 4 ? (h % 3) * 8 : 0);
                source = (OP == 4 ? i/8 * 8 + h/3 : i/8 * 24 + h) * COLS + c;
            } else {
                r = (i % B) * 8 + 1 + i / B;
                source = (r / 32) * COLS + c;
            }
            // DRAM and L1 must have the same low six bits on input reads.
            const uint32_t dest = OP >= 3 ? tile + face(j) : tile + 4096 + 128*j + (r&1)*32;
            noc_async_read(src.get_noc_addr(source, face(r)), dest, 32);
            noc_async_read(src.get_noc_addr(source, face(r) + 512), dest + (OP >= 3 ? 512 : 64), 32);
        }
        noc_async_read_barrier();
        if constexpr (OP < 3) {
            invalidate_l1_cache();
            auto* ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
            for (uint32_t j=0; j<32; ++j) {
                const uint32_t dest = face(j)/4;
                const uint32_t i = t*32+j < ROWS ? t*32+j : 0;
                const uint32_t r = OP == 0 ? i/8 : (i%B)*8+1+i/B;
                const bool fill = OP == 0 && j%8;
                const uint32_t base = fill ? 512 : 1024+32*j+(r&1)*8;
                for (uint32_t n=0; n<8; ++n) {
                    ptr[dest+n] = ptr[base+n];
                    ptr[dest+n+128] = ptr[base+(fill ? 128 : 16)+n];
                }
            }
        }
        noc_async_write(tile, out.get_noc_addr(job), 2048);
        noc_async_write_barrier();
    }
}
