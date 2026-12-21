// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t keep = get_compile_time_arg_val(1);
constexpr bool mirror = get_compile_time_arg_val(2) == 2;
constexpr uint32_t tile_bytes = 4096;

uint32_t offset(uint32_t row, uint32_t half) {
    return (row / 16 * 2 + half) * 1024 + row % 16 * 64;
}

void kernel_main() {
    constexpr auto meta_args = TensorAccessorArgs<3>();
    constexpr auto x_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
    constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto meta = TensorAccessor(meta_args, get_common_arg_val<uint32_t>(0), 32);
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(1), INK_BF16_TAIL ? 2048 : tile_bytes);
    const auto y = TensorAccessor(y_args, get_common_arg_val<uint32_t>(2), tile_bytes);
    const uint32_t scratch = get_write_ptr(0);
    const uint32_t metadata = get_write_ptr(1);
    noc_async_read<32>(meta.get_noc_addr(0), metadata, 32);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto* meta_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(metadata);
    const uint32_t valid = meta_words[1];
    // A continuation shorter than the convolution history needs one
    // or two rows from the preceding chunk. Its writer owns this column
    // exclusively and reads y before writing either copy.
    const bool carry = keep > 1 && valid < keep && meta_words[2] != 0;
    for (uint32_t col = get_arg_val<uint32_t>(0); col < get_arg_val<uint32_t>(1); ++col) {
        for (uint32_t i = 0; i < tile_bytes; i += MEM_ZEROS_SIZE) {
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), scratch + i, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        if (carry) {
            const auto prior = y.get_noc_addr(col);
            for (uint32_t lag = valid; lag < keep; ++lag) {
                for (uint32_t half = 0; half < 2; ++half) {
                    noc_async_read<64>(prior + offset(lag - valid, half), scratch + offset(lag, half), 64);
                }
            }
        }
        for (uint32_t lag = 0; lag < keep && lag < valid; ++lag) {
            const uint32_t row = valid - 1 - lag;
            const auto src = x.get_noc_addr(row / 32 * INK_TAIL_STRIDE + INK_TAIL_START + col);
            for (uint32_t half = 0; half < 2; ++half) {
#if INK_BF16_TAIL
                // A 16-channel BF16 row is half the DRAM alignment.
                // Read its aligned pair and select the right half in L1.
                const uint32_t pair=offset(row%32,half)/2 & ~63u;
                noc_async_read<64>(src + pair, get_write_ptr(2) + offset(lag,half), 64);
#else
                noc_async_read<64>(src + offset(row % 32, half), scratch + offset(lag, half), 64);
#endif
            }
        }
        noc_async_read_barrier();
#if INK_BF16_TAIL
        invalidate_l1_cache();
        for (uint32_t lag=0; lag<keep && lag<valid; ++lag) {
            for (uint32_t half=0; half<2; ++half) {
                const uint32_t pos=offset(lag,half);
                const auto* input=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(2)+pos+((valid-1-lag)%2)*32);
                auto* output=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch+pos);
                for (uint32_t j=0; j<8; ++j) {
                    const uint32_t pair=input[j];
                    output[2*j] = pair<<16;
                    output[2*j+1] = pair & 0xffff0000u;
                }
            }
        }
#endif
        noc_async_write<tile_bytes>(scratch, y.get_noc_addr(col), tile_bytes);
        if constexpr (mirror) {
            const auto history = TensorAccessor(y_args, get_common_arg_val<uint32_t>(3), tile_bytes);
            noc_async_write<tile_bytes>(scratch, history.get_noc_addr(col), tile_bytes);
        }
        noc_async_write_barrier();
    }
}
