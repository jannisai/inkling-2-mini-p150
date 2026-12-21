// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
#include "../worker_range.hpp"

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr uint32_t element_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t row_bytes = 16 * element_bytes;
    constexpr uint32_t face_bytes = 16 * row_bytes;
    constexpr uint32_t page_bytes = 4 * face_bytes;
    constexpr auto ma = TensorAccessorArgs<2>();
    constexpr auto ra = TensorAccessorArgs<ma.next_compile_time_args_offset()>();
    const auto matrix = TensorAccessor(ma, get_common_arg_val<uint32_t>(3), page_bytes);
    const auto range = InkWorkerRange::current();
    const uint32_t scratch = get_write_ptr(0);
    for (uint32_t col = range.first; col < range.stop; ++col) {
        const auto base = matrix.get_noc_addr(col);
#ifdef GATHER_ROWS
        // Each source starts at the first row of a different DRAM face. Keep its
        // L1 destination 64-byte aligned on Blackhole, including odd BF16 rows.
        // Face 0's rows are staged from 0, face 1's from stage1: the face itself
        // while the staged rows fit in it (up to 8 BF16 rows, 16 FP32), else
        // right behind face 0's (9 to 16 BF16 rows, 2 KB: the scratch tile).
        constexpr uint32_t read_stride = 64;
        constexpr uint32_t stage1 = rows*read_stride > face_bytes ? rows*read_stride : face_bytes;
        static_assert(rows <= 16 && stage1 + rows*read_stride <= page_bytes, "16 rows at most: faces 0 and 1");
        for (uint32_t i = 0; i < rows; ++i) {
            const auto row = TensorAccessor(ra, get_common_arg_val<uint32_t>(4+i), page_bytes);
            const auto src = row.get_noc_addr(col);
            noc_async_read(src, scratch+i*read_stride, read_stride);
            noc_async_read(src+face_bytes, scratch+stage1+i*read_stride, read_stride);
        }
        noc_async_read_barrier();
        if constexpr (row_bytes < read_stride) {
            invalidate_l1_cache();
            constexpr uint32_t row_words = row_bytes/sizeof(uint32_t), stride_words = read_stride/sizeof(uint32_t);
            // Compact downwards in ascending row order, face 0 first: its rows then fill
            // [0, rows*row_bytes) and free the space face 1's rows move down into. A
            // row already where it belongs (face 0's row zero, and face 1's while it is
            // staged in its own face) stays.
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t from = face ? stage1 : 0, to = face ? face_bytes : 0;
                volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + from);
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + to);
                for (uint32_t i = (from == to ? 1 : 0); i < rows; ++i) {
                    for (uint32_t w = 0; w < row_words; ++w) {
                        dst[i*row_words+w] = src[i*stride_words+w];
                    }
                }
            }
        }
        noc_async_write(scratch, base, rows*row_bytes);
        noc_async_write(scratch+face_bytes, base+face_bytes, rows*row_bytes);
#else
        noc_async_read(base, scratch, rows*row_bytes);
        noc_async_read(base+face_bytes, scratch+face_bytes, rows*row_bytes);
        noc_async_read_barrier();
        for (uint32_t i = 0; i < rows; ++i) {
            const auto row = TensorAccessor(ra, get_common_arg_val<uint32_t>(4+i), page_bytes);
            const auto dst = row.get_noc_addr(col);
            noc_async_write(scratch+i*row_bytes, dst, row_bytes);
            noc_async_write(scratch+face_bytes+i*row_bytes, dst+face_bytes, row_bytes);
        }
#endif
        noc_async_write_barrier();
    }
}
