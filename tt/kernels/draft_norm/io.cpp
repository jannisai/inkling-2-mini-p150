// SPDX-License-Identifier: MIT
// Pack each live proposal row on its own worker. Reader and writer
// each issue half of the gathers and half of the scatters. The third
// dense tile contains only 256 live values, so clear the rest before
// the reduction even when this core just ran another program.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t side = get_compile_time_arg_val(0);
    constexpr uint32_t piece = get_compile_time_arg_val(1);
    constexpr auto xa = TensorAccessorArgs<2>();
    constexpr auto wa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ya = TensorAccessorArgs<wa.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xa, get_arg_val<uint32_t>(0), 64*piece);
    const auto w = TensorAccessor(wa, get_arg_val<uint32_t>(1), 64*piece);
    const auto y = TensorAccessor(ya, get_arg_val<uint32_t>(2), 2048);
    const uint32_t row = get_arg_val<uint32_t>(3);
    auto* gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    constexpr uint32_t first = side*36, last = first+36;
    const uint32_t part = (row & 15) + ((row & 16) << 1);
    const uint32_t tile = 72*(row >> 5);
    if constexpr (side == 0) {
        cb_reserve_back(0, 3);
        cb_reserve_back(1, 3);
        for (uint32_t j = 0; j < 3; ++j)
            noc_async_read(w.get_noc_addr(j), get_write_ptr(1)+j*64*piece, 64*piece);
    } else {
        constexpr uint32_t tail = 48*piece;
        for (uint32_t off = 0; off < tail; off += MEM_ZEROS_SIZE) {
            const uint32_t rem = tail-off;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), get_write_ptr(0)+144*piece+off,
                           rem < MEM_ZEROS_SIZE ? rem : MEM_ZEROS_SIZE);
        }
    }
    const uint32_t local = get_write_ptr(0);
    // DRAM reads require matching alignment modulo 64. In BF16, one
    // of each pair of face rows is off by 32 B. Receive just that face
    // in a same-parity scratch slot, then compact it with an L1 transfer.
    const uint32_t tmp = get_write_ptr(4);
    if constexpr (piece == 32) {
        const uint32_t odd = part & 1;
        for (uint32_t t = first; t < last; ++t) {
            noc_async_read(x.get_noc_addr(tile+t, (part+16*odd)*32), local+64*t+32*odd, 32);
            noc_async_read(x.get_noc_addr(tile+t, (part+16*(1-odd))*32), tmp+64*t+32*odd, 32);
        }
        noc_async_read_barrier();
        for (uint32_t t = first; t < last; ++t)
            noc_async_read(get_noc_addr(tmp+64*t+32*odd), local+64*t+32*(1-odd), 32);
    } else {
        for (uint32_t t = first; t < last; ++t) {
            noc_async_read(x.get_noc_addr(tile+t, part*piece), local+2*t*piece, piece);
            noc_async_read(x.get_noc_addr(tile+t, (part+16)*piece), local+(2*t+1)*piece, piece);
        }
    }
    noc_async_read_barrier();
    if constexpr (side == 0) {
        noc_semaphore_wait(gate, 1);
        noc_semaphore_set(gate, 0);
        cb_push_back(0, 3);
        cb_push_back(1, 3);
    } else {
        noc_semaphore_set(gate, 1);
    }
    cb_wait_front(3, 3);
    const uint32_t src = get_read_ptr(3);
    for (uint32_t t = first; t < last; ++t) {
        noc_async_write(src+64*t, y.get_noc_addr(tile+t, 32*part), 32);
        noc_async_write(src+64*t+32, y.get_noc_addr(tile+t, 32*(part+16)), 32);
    }
    noc_async_write_barrier();
    if constexpr (side == 0) {
        noc_semaphore_set(gate, 1);
    } else {
        noc_semaphore_wait(gate, 1);
        noc_semaphore_set(gate, 0);
        cb_pop_front(3, 3);
    }
}
