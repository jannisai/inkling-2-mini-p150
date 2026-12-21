// SPDX-License-Identifier: MIT
//
// expert_activation writer for packed slots (INKLING_ACTIVATION_STAGE=1): the same output as compact_write.cpp,
// written with one wait per job instead of one per output tile.
//
// A job's compute tile holds `slots` expert rows (slot r on face rows 2r of faces 0 and 1, compact_read.cpp). Each
// becomes row 0 of its own output tile, the other 31 rows zero. compact_write.cpp stages one output tile at a time
// and waits for each 2,048-byte write before it fills the next; here every slot has its own staging tile, zeroed
// once through the NoC from the core's zero region, so the job's writes go out together and the writer waits once.
//
// Compile-time args: 0 output tiles per slot row (columns), 1 slots, then TensorAccessorArgs(out)
// Runtime args:      0 output address, 1 first job, 2 end of the jobs

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cols = get_compile_time_arg_val(0), slots = get_compile_time_arg_val(1);
    constexpr uint32_t TILE_BYTES = 2048;
    constexpr auto args = TensorAccessorArgs<2>();
    const auto out = TensorAccessor(args, get_arg_val<uint32_t>(0), TILE_BYTES);
    cb_reserve_back(3, slots);
    const uint32_t stage = get_write_ptr(3);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t start = 0; start < slots * TILE_BYTES; start += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, stage + start, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    for (uint32_t job = get_arg_val<uint32_t>(1); job < get_arg_val<uint32_t>(2); ++job) {
        cb_wait_front(2, 1);
        const auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(2));
        invalidate_l1_cache();
        for (uint32_t row = 0; row < slots; ++row) {
            auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + row * TILE_BYTES);
            for (uint32_t half = 0; half < 2; ++half) {
                for (uint32_t j = 0; j < 8; ++j) {
                    dst[half * 128 + j] = src[half * 128 + row * 16 + j];
                }
            }
            noc_async_write(stage + row * TILE_BYTES, out.get_noc_addr((job / cols * slots + row) * cols + job % cols),
                            TILE_BYTES);
        }
        noc_async_write_barrier();  // before the next job overwrites the staged rows
        cb_pop_front(2, 1);
    }
    cb_push_back(3, slots);
}
