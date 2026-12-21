// SPDX-License-Identifier: MIT
//
// rownorm writer: scatters the dense result tiles back into tile row 0 of a [1,1,1,D] tile-layout tensor.
// Inverse of the reader's mapping: dense piece c (64 bytes at byte 64*c) goes to source tile c/2, face c%2,
// face row 0. Tile rows 1..31 of the output are not written (they are padding of a one-row tensor).
//
// Written against tt-metal main 4e703b1 (2026-11-26), from tt-metal's own headers only.
//
// Compile-time args: 0 cb_out, 1 D, then TensorAccessorArgs(out)
// Runtime args:      0 output buffer address

//
// ROWNORM_FAST_IO (with ROWNORM_SPLIT_INPUT): see reader.cpp. This kernel reads the second half of the input
// pieces and writes the first half of the result, bank by bank; the reader kernel does the other halves. Extra
// compile-time args at the end: banks of x, banks of out.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#ifdef ROWNORM_FAST_IO
namespace {
template <typename Accessor>
inline bool banked(const Accessor& tensor, uint32_t banks, uint32_t tiles) {
    return banks != 0 && tiles > banks && (tensor.get_noc_addr(banks, 0) >> 32) == (tensor.get_noc_addr(0, 0) >> 32);
}

template <typename Accessor>
inline void read_pieces(const Accessor& tensor, uint32_t begin, uint32_t end, uint32_t tiles, uint32_t banks,
                        uint32_t dst, uint32_t piece, uint32_t face) {
    if (!banked(tensor, banks, tiles)) {
        for (uint32_t t = begin; t < end; ++t) {
            noc_async_read(tensor.get_noc_addr(t, 0), dst + 2 * t * piece, piece);
            noc_async_read(tensor.get_noc_addr(t, face), dst + (2 * t + 1) * piece, piece);
        }
        return;
    }
    const uint32_t stride = static_cast<uint32_t>(tensor.get_noc_addr(banks, 0)) - static_cast<uint32_t>(tensor.get_noc_addr(0, 0));
    for (uint32_t bank = 0; bank < banks; ++bank) {
        uint32_t t = begin + (bank + banks - begin % banks) % banks;
        if (t >= end) {
            continue;
        }
        const uint64_t base = tensor.get_noc_addr(t, 0);
        noc_async_read_one_packet_set_state(base, piece);
        for (uint32_t low = static_cast<uint32_t>(base); t < end; t += banks, low += stride) {
            noc_async_read_one_packet_with_state(low, dst + 2 * t * piece);
            noc_async_read_one_packet_with_state(low + face, dst + (2 * t + 1) * piece);
        }
    }
}

template <typename Accessor>
inline void write_pieces(const Accessor& tensor, uint32_t begin, uint32_t end, uint32_t tiles, uint32_t banks,
                         uint32_t src, uint32_t piece, uint32_t face) {
    if (!banked(tensor, banks, tiles)) {
        for (uint32_t t = begin; t < end; ++t) {
            noc_async_write(src + 2 * t * piece, tensor.get_noc_addr(t, 0), piece);
            noc_async_write(src + (2 * t + 1) * piece, tensor.get_noc_addr(t, face), piece);
        }
        return;
    }
    const uint32_t stride = static_cast<uint32_t>(tensor.get_noc_addr(banks, 0)) - static_cast<uint32_t>(tensor.get_noc_addr(0, 0));
    for (uint32_t bank = 0; bank < banks; ++bank) {
        uint32_t t = begin + (bank + banks - begin % banks) % banks;
        if (t >= end) {
            continue;
        }
        const uint64_t base = tensor.get_noc_addr(t, 0);
        noc_async_write_one_packet_set_state(base, piece);
        for (uint32_t low = static_cast<uint32_t>(base); t < end; t += banks, low += stride) {
            noc_async_write_one_packet_with_state(src + 2 * t * piece, low);
            noc_async_write_one_packet_with_state(src + (2 * t + 1) * piece, low + face);
        }
    }
}
}  // namespace
#endif

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t row_len = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();

#ifdef ROWNORM_BF16
    constexpr uint32_t PIECE_BYTES = 16 * sizeof(uint16_t);
#else
    constexpr uint32_t PIECE_BYTES = 16 * sizeof(float);
#endif
    constexpr uint32_t FACE_BYTES = 16 * PIECE_BYTES;
    constexpr uint32_t TILE_BYTES = 4 * FACE_BYTES;
    constexpr uint32_t n_src_tiles = row_len / 32;
    constexpr uint32_t n_pieces = 2 * n_src_tiles;
    constexpr uint32_t n_dense_tiles = (n_pieces * PIECE_BYTES + TILE_BYTES - 1) / TILE_BYTES;

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const auto out = TensorAccessor(out_args, out_addr);

#ifdef ROWNORM_SPLIT_INPUT
    // The input CB holds the entire row exactly once per program. Both DMs see the
    // same initial CB base. The reader owns its FIFO and waits for this DMA to finish.
    constexpr uint32_t next = out_args.next_compile_time_args_offset();
    constexpr uint32_t cb_x = get_compile_time_arg_val(next);
    constexpr auto x_args = TensorAccessorArgs<next + 1>();
    constexpr uint32_t input_piece = 16 * sizeof(float);
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(1), 4096);
    const uint32_t dst = get_write_ptr(cb_x);
#ifdef ROWNORM_FAST_IO
    constexpr uint32_t x_banks = get_compile_time_arg_val(x_args.next_compile_time_args_offset());
    constexpr uint32_t out_banks = get_compile_time_arg_val(x_args.next_compile_time_args_offset() + 1);
    read_pieces(x, n_src_tiles / 2, n_src_tiles, n_src_tiles, x_banks, dst, input_piece, 16 * input_piece);
#else
    for (uint32_t t = n_src_tiles / 2; t < n_src_tiles; ++t) {
        noc_async_read(x.get_noc_addr(t, 0), dst + 2 * t * input_piece, input_piece);
        noc_async_read(x.get_noc_addr(t, 16 * input_piece), dst + (2 * t + 1) * input_piece, input_piece);
    }
#endif
    noc_async_read_barrier();
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_set(ready, 1);
#endif

    cb_wait_front(cb_out, n_dense_tiles);
    const uint32_t src = get_read_ptr(cb_out);

#ifdef ROWNORM_FAST_IO
    write_pieces(out, 0, n_src_tiles / 2, n_src_tiles, out_banks, src, PIECE_BYTES, FACE_BYTES);
    noc_async_write_barrier();
    // The reader kernel writes the other half from the same buffer and raises the semaphore when it is done.
    noc_semaphore_wait(ready, 1);
    noc_semaphore_set(ready, 0);
#else
    for (uint32_t t = 0; t < n_src_tiles; ++t) {
        noc_async_write(src + (2 * t) * PIECE_BYTES, out.get_noc_addr(t, 0), PIECE_BYTES);
        noc_async_write(src + (2 * t + 1) * PIECE_BYTES, out.get_noc_addr(t, FACE_BYTES), PIECE_BYTES);
    }
    noc_async_write_barrier();
#endif

    cb_pop_front(cb_out, n_dense_tiles);
}
