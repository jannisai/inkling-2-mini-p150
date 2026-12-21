// SPDX-License-Identifier: MIT
//
// rownorm reader: gathers one [1,1,1,D] float32 row out of its tile-layout tensor into dense tiles.
//
// A [1,1,1,D] row in TILE_LAYOUT occupies D/32 tiles of 4096 bytes, and only tile row 0 of each tile carries
// data: 16 values at the start of face 0 (byte 0) and 16 at the start of face 1 (byte 1024). Stock ops move
// and compute all 4096 bytes of every tile. This reader pulls just those two 64-byte pieces per tile and
// places piece c at byte 64*c of the destination, so the compute kernel sees ceil(D/1024) full tiles
// (3 for D=2304) instead of D/32 (72). Element order inside a dense tile does not matter for an elementwise
// op or a full sum; the writer applies the inverse mapping.
//
// Written against tt-metal main 4e703b1 (2026-11-26), from tt-metal's own headers only.
//
// Compile-time args: 0 cb_x, 1 cb_w, 2 D, then TensorAccessorArgs(x) [, TensorAccessorArgs(w_dense)]
// Runtime args:      0 x buffer address, 1 dense weight buffer address (ignored when unweighted)
// Defines:           ROWNORM_WEIGHTED (optional)
//
// ROWNORM_FAST_IO (with ROWNORM_SPLIT_INPUT): both data-movement processors read half of the input pieces and
// write half of the output pieces, and they address the pieces bank by bank. Tiles t and t + banks of an
// interleaved DRAM tensor lie one page apart on the same bank, so one request state serves all pieces of a bank
// and a piece costs two register writes and the send. Extra compile-time args after the accessors above:
// banks of x (0: plain requests), cb_out, banks of out, TensorAccessorArgs(out); runtime arg 2: output address.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#ifdef ROWNORM_FAST_IO
namespace {
// True when pages p and p + banks of the tensor share an endpoint: the layout the bank loops below rely on.
template <typename Accessor>
inline bool banked(const Accessor& tensor, uint32_t banks, uint32_t tiles) {
    return banks != 0 && tiles > banks && (tensor.get_noc_addr(banks, 0) >> 32) == (tensor.get_noc_addr(0, 0) >> 32);
}

// Row pieces of tiles [begin, end): piece 2t from byte 0 of tile t, piece 2t+1 from byte `face`.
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
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t row_len = get_compile_time_arg_val(2);
    constexpr auto x_args = TensorAccessorArgs<3>();

    constexpr uint32_t PIECE_BYTES = 16 * sizeof(float);  // one face row
    constexpr uint32_t FACE_BYTES = 16 * PIECE_BYTES;
    constexpr uint32_t TILE_BYTES = 4 * FACE_BYTES;
    constexpr uint32_t n_src_tiles = row_len / 32;
    constexpr uint32_t n_pieces = 2 * n_src_tiles;
    constexpr uint32_t n_dense_tiles = (n_pieces * PIECE_BYTES + TILE_BYTES - 1) / TILE_BYTES;
    static_assert(row_len % 32 == 0, "rownorm: D must be a multiple of 32");

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const auto x = TensorAccessor(x_args, x_addr);

    cb_reserve_back(cb_x, n_dense_tiles);
    const uint32_t dst = get_write_ptr(cb_x);

    // The tail of the last dense tile is not covered by any piece. It takes part in the sum of squares, so it
    // has to be zero.
#ifdef ROWNORM_DMA_TAIL
    // The reader's final barrier covers these zero reads and the disjoint live pieces.
    constexpr uint32_t tail_begin = n_pieces * PIECE_BYTES;
    constexpr uint32_t dense_end = n_dense_tiles * TILE_BYTES;
    for (uint32_t offset = tail_begin; offset < dense_end; offset += MEM_ZEROS_SIZE) {
        const uint32_t left = dense_end - offset;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst + offset, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
#else
    {
        volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(dst + n_pieces * PIECE_BYTES);
        volatile uint32_t* const end = reinterpret_cast<volatile uint32_t*>(dst + n_dense_tiles * TILE_BYTES);
        while (p < end) {
            *p++ = 0;
        }
    }
#endif

#ifdef ROWNORM_SPLIT_INPUT
    constexpr uint32_t reader_tiles = n_src_tiles / 2;
#else
    constexpr uint32_t reader_tiles = n_src_tiles;
#endif
#ifdef ROWNORM_WEIGHTED
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t after_inputs = w_args.next_compile_time_args_offset();
#else
    constexpr uint32_t after_inputs = x_args.next_compile_time_args_offset();
#endif
#ifdef ROWNORM_FAST_IO
    constexpr uint32_t x_banks = get_compile_time_arg_val(after_inputs);
    read_pieces(x, 0, reader_tiles, n_src_tiles, x_banks, dst, PIECE_BYTES, FACE_BYTES);
#else
    (void)after_inputs;
    for (uint32_t t = 0; t < reader_tiles; ++t) {
        noc_async_read(x.get_noc_addr(t, 0), dst + (2 * t) * PIECE_BYTES, PIECE_BYTES);
        noc_async_read(x.get_noc_addr(t, FACE_BYTES), dst + (2 * t + 1) * PIECE_BYTES, PIECE_BYTES);
    }
#endif

#ifdef ROWNORM_WEIGHTED
    // The weight is stored on the device already in the dense arrangement (see rownorm.py), so it is
    // n_dense_tiles plain page reads.
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const auto w = TensorAccessor(w_args, w_addr);
    cb_reserve_back(cb_w, n_dense_tiles);
    const uint32_t w_dst = get_write_ptr(cb_w);
    for (uint32_t t = 0; t < n_dense_tiles; ++t) {
        noc_async_read(w.get_noc_addr(t, 0), w_dst + t * TILE_BYTES, TILE_BYTES);
    }
#endif

    noc_async_read_barrier();
#ifdef ROWNORM_SPLIT_INPUT
    // Both DMs target different bytes of one reserved input. Only this reader publishes it.
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(ready, 1);
    noc_semaphore_set(ready, 0);
#endif
    cb_push_back(cb_x, n_dense_tiles);
#ifdef ROWNORM_WEIGHTED
    cb_push_back(cb_w, n_dense_tiles);
#endif

#ifdef ROWNORM_FAST_IO
    // The second half of the result. The writer kernel owns the output buffer: it frees it only after this
    // processor has signalled that its pieces are on their way and acknowledged.
    constexpr uint32_t cb_out = get_compile_time_arg_val(after_inputs + 1);
    constexpr uint32_t out_banks = get_compile_time_arg_val(after_inputs + 2);
    constexpr auto out_args = TensorAccessorArgs<after_inputs + 3>();
#ifdef ROWNORM_BF16
    constexpr uint32_t OUT_PIECE = 16 * sizeof(uint16_t);
#else
    constexpr uint32_t OUT_PIECE = 16 * sizeof(float);
#endif
    constexpr uint32_t out_dense_tiles = (n_pieces * OUT_PIECE + 64 * OUT_PIECE - 1) / (64 * OUT_PIECE);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2));
    cb_wait_front(cb_out, out_dense_tiles);
    write_pieces(out, n_src_tiles / 2, n_src_tiles, n_src_tiles, out_banks, get_read_ptr(cb_out), OUT_PIECE, 16 * OUT_PIECE);
    noc_async_write_barrier();
    noc_semaphore_set(ready, 1);
#endif
}
