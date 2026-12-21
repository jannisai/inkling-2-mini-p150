// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t K_BYTES = get_compile_time_arg_val(0);
constexpr uint32_t V_BYTES = get_compile_time_arg_val(1);
constexpr auto k_args = TensorAccessorArgs<2>();
constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();

inline auto words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}
inline uint32_t lane(uint32_t r) { return (r >> 4) * 32 + (r & 15); }

inline uint32_t token_tile(uint32_t physical, uint32_t work, uint32_t side) {
    const uint32_t head = (work & 3) * 2 + side;
    return (physical >> 6) * 64 + head * 8 + ((physical >> 5) & 1) * 4 + (work >> 2);
}
}

void kernel_main() {
    const uint32_t kind = get_arg_val<uint32_t>(0);
    const uint32_t base = get_arg_val<uint32_t>(1);
    const uint32_t rows = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);
    const auto key = TensorAccessor(k_args, base, K_BYTES);
    const auto value = TensorAccessor(v_args, base, V_BYTES);
    const uint32_t cb = kind ? 5 : 1;
    const bool narrow = (kind ? V_BYTES : K_BYTES) == 576;
    cb_reserve_back(6, 1);
    const uint32_t aligned = get_write_ptr(6);
    cb_reserve_back(4, 1);
    const uint32_t exp = get_write_ptr(4);
    cb_wait_front(2, 1);
    const auto info = words(get_read_ptr(2));
    // Fetch only the 64-byte exponent header. A temporal tile is
    // owned by one worker, even when the update crosses a page.
    for (uint32_t j = 0; j < count; ++j) {
        for (uint32_t r = 0; r < rows; ++r) {
            if (r && (info[r] >> 5) == (info[r-1] >> 5)) continue;
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t id = token_tile(info[r], first + j, h);
                const uint32_t slot = 2 * (j * rows + r) + h;
                noc_async_read(kind ? value.get_noc_addr(id) : key.get_noc_addr(id), exp + 64 * slot, 64);
            }
        }
    }
    noc_async_read_barrier();
    cb_wait_front(cb, 1);
    invalidate_l1_cache();
    const uint32_t packed = get_read_ptr(cb);
    for (uint32_t j = 0; j < count; ++j) {
        for (uint32_t r = 0; r < rows;) {
            uint32_t end = r + 1;
            const uint32_t start = info[r];
            while (end < rows && (start >> 5) == (info[end] >> 5)) ++end;
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t id = token_tile(start, first+j, h);
                const uint64_t dest = kind ? value.get_noc_addr(id) : key.get_noc_addr(id);
                const uint32_t header = exp + 64 * (2 * (j * rows + r) + h);
                for (uint32_t i = r; i < end; ++i) {
                    const uint32_t src = lane(2 * (j * rows + i) + h);
                    const uint32_t row = lane(info[i] & 31);
                    for (uint32_t f = 0; f < 32; f += 16) {
                        const uint32_t s = src + f, d = row + f;
                        const uint32_t b = (words(packed)[s >> 2] >> ((s & 3) * 8)) & 255;
                        const uint32_t off = (d & 3) * 8;
                        auto dst = words(header) + (d >> 2);
                        *dst = (*dst & ~(255u << off)) | (b << off);
                        if (!narrow) {
                            noc_async_write(packed + 64 + s * 16, dest + 64 + d * 16, 16);
                        } else {
                            // Source and destination need the same offset within
                            // a 16-byte NoC word. Retain the source until the barrier.
                            uint32_t p = packed + 64 + s * 8;
                            if ((s ^ d) & 1) {
                                const uint32_t temp = aligned + s * 16 + (d & 1) * 8;
                                words(temp)[0] = words(p)[0];
                                words(temp)[1] = words(p)[1];
                                p = temp;
                            }
                            noc_async_write(p, dest + 64 + d * 8, 8);
                        }
                    }
                }
                noc_async_write(header, dest, 64);
            }
            r = end;
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb, 1);
    cb_pop_front(2, 1);
}
