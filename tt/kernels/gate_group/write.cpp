// SPDX-License-Identifier: MIT
//
// gate_group writer: worker w (0..35) of gate j. See gate_group.py.
//
//   1. its controller partial (row 0 of faces 0 and 1) into block s of leader n's CB_RECV, s = w % 18,
//      n = w / 18 (the leader of N-tile n is worker 18 n)
//   2. leaders: wait for the 18 blocks, hand them to the compute kernel, send c's N-tile n (row 0 of faces 0
//      and 1 of the result, which lie in its first two face rows) to tile n of every worker's CB_C
//   3. wait for both halves of c
//   4. its norm partial (first face row) into block w of worker 0's CB_RECVN
//   5. worker 0: wait for the 36 blocks, hand them over, send the inverse norm to every worker's CB_INV
//   6. wait for the inverse norm, then write row 0 of output tiles 2w, 2w+1 (bfloat16)
//
// Semaphores: 0 blocks at a leader, 1 halves of c at a worker, 2 norm blocks at worker 0, 3 the inverse norm.
// With PULL (INKLING_GATE_PULL=1) the two broadcasts send only the semaphore increments: c stays in the first page
// of each leader's CB_CL and the inverse norm in that of worker 0's CB_INVL, which have the same address on every
// worker, and each worker reads them itself once it is told (two reads of 64 bytes per half of c, one for the
// inverse norm), instead of one processor writing 72 and 36 rows one after the other. The data stays in place
// until the program ends: neither buffer is filled twice.
// With MCAST (INKLING_GATE_MCAST=1) the two broadcasts (steps 2 and 5) are NoC multicasts to the rectangles of the
// gate's workers, the data first and then a semaphore set to 1 on the same NoC (it arrives after the data); c's
// halves set semaphores 1 and 4, the inverse norm 3; semaphore 5 holds the 1 that is sent.
// Compile-time args: TensorAccessorArgs of the output; with MCAST then the rectangles a gate's list has room for
// Common runtime args: per gate the output address, then NoC x | y << 16 of its 36 workers; with MCAST instead of
//                    the 36: those of workers 0 and 18, the number of rectangles, and per rectangle three words:
//                    start x | y << 16, end x | y << 16, cores
// Runtime args:      0 w, 1 the gate j, with MCAST 2 the rectangle of this worker

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t CB_PART = 2, CB_RECV = 3, CB_CL = 4, CB_C = 5, CB_NP = 10, CB_RECVN = 11, CB_INVL = 12;
constexpr uint32_t CB_INV = 13, CB_OUT = 15;
constexpr auto out_args = TensorAccessorArgs<0>();
constexpr uint32_t STRIPES = 18, WORKERS = 36;
#ifdef MCAST
constexpr uint32_t MAX_RECTS = get_compile_time_arg_val(out_args.next_compile_time_args_offset());
constexpr uint32_t PER_GATE = 4 + 3 * MAX_RECTS, RECTS = 3;      // address, workers 0 and 18, rectangles
#else
constexpr uint32_t PER_GATE = 1 + WORKERS;
#endif
constexpr uint32_t F32_TILE = 4096, F32_FACE1 = 1024, F32_ROW = 64, BLOCK = 256;
constexpr uint32_t BF16_TILE = 2048, BF16_FACE1 = 512, BF16_ROW = 32;

// Worker i of gate j (with MCAST only workers 0 and 18 are listed: the leaders, to which partials go).
inline uint64_t worker(uint32_t j, uint32_t i, uint32_t address) {
#ifdef MCAST
    const uint32_t xy = get_common_arg_val<uint32_t>(PER_GATE * j + 1 + (i == 0 ? 0 : 1));
#else
    const uint32_t xy = get_common_arg_val<uint32_t>(PER_GATE * j + 1 + i);
#endif
    return get_noc_addr(xy & 0xffff, xy >> 16, address);
}

inline volatile tt_l1_ptr uint32_t* semaphore(uint32_t id) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id));
}

// Wait for `count` arrivals on a local semaphore, then reset it for the next launch.
inline void arrivals(uint32_t id, uint32_t count) {
    noc_semaphore_wait(semaphore(id), count);
    noc_semaphore_set(semaphore(id), 0);
}

#ifdef MCAST
// `bytes` at `src` (and `bytes2` at `src2`) to `dst` (`dst2`) of every worker of gate j, then semaphore `sem` set to
// 1 there. `mine`: the rectangle that holds this core (the loopback form, which writes this core as well).
inline void broadcast(uint32_t j, uint32_t mine, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src2,
                      uint32_t dst2, uint32_t bytes2, uint32_t sem) {
    const uint32_t base = PER_GATE * j + RECTS;
    const uint32_t rects = get_common_arg_val<uint32_t>(base);
    const uint32_t one = get_semaphore(5);
    for (uint32_t r = 0; r < rects; ++r) {
        const uint32_t a = get_common_arg_val<uint32_t>(base + 1 + 3 * r);
        const uint32_t b = get_common_arg_val<uint32_t>(base + 2 + 3 * r);
        const uint32_t cores = get_common_arg_val<uint32_t>(base + 3 + 3 * r);
        const uint32_t x0 = a & 0xffff, y0 = a >> 16, x1 = b & 0xffff, y1 = b >> 16;
        const uint64_t to = get_noc_multicast_addr(x0, y0, x1, y1, dst);
        const uint64_t to2 = get_noc_multicast_addr(x0, y0, x1, y1, dst2);
        if (r == mine && cores == 1) {                     // this core alone: a multicast to the sender only is undefined
            noc_async_write(src, get_noc_addr(x0, y0, dst), bytes);
            if (bytes2) {
                noc_async_write(src2, get_noc_addr(x0, y0, dst2), bytes2);
            }
        } else if (r == mine) {
            noc_async_write_multicast_loopback_src(src, to, bytes, cores);
            if (bytes2) {
                noc_async_write_multicast_loopback_src(src2, to2, bytes2, cores);
            }
        } else {
            noc_async_write_multicast(src, to, bytes, cores);
            if (bytes2) {
                noc_async_write_multicast(src2, to2, bytes2, cores);
            }
        }
    }
    for (uint32_t r = 0; r < rects; ++r) {
        const uint32_t a = get_common_arg_val<uint32_t>(base + 1 + 3 * r);
        const uint32_t b = get_common_arg_val<uint32_t>(base + 2 + 3 * r);
        const uint32_t cores = get_common_arg_val<uint32_t>(base + 3 + 3 * r);
        const uint64_t flag = get_noc_multicast_addr(a & 0xffff, a >> 16, b & 0xffff, b >> 16, get_semaphore(sem));
        if (r == mine && cores == 1) {
            noc_semaphore_set_remote(one, get_noc_addr(a & 0xffff, a >> 16, get_semaphore(sem)));
        } else if (r == mine) {
            noc_semaphore_set_multicast_loopback_src(one, flag, cores);
        } else {
            noc_semaphore_set_multicast(one, flag, cores);
        }
    }
    noc_async_write_barrier();
}

// Wait until semaphore `id` was set to 1, then clear it for the next launch.
inline void flagged(uint32_t id) {
    noc_semaphore_wait(semaphore(id), 1);
    noc_semaphore_set(semaphore(id), 0);
}
#endif
}  // namespace

void kernel_main() {
    const uint32_t w = get_arg_val<uint32_t>(0), j = get_arg_val<uint32_t>(1);
    const uint32_t s = w % STRIPES, n = w / STRIPES;
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(PER_GATE * j), BF16_TILE);
    // The buffers below have the same address on every worker of the program until their first reserve.
    const uint32_t recv = get_write_ptr(CB_RECV), recvn = get_write_ptr(CB_RECVN);
    const uint32_t c_tiles = get_write_ptr(CB_C), inv_tile = get_write_ptr(CB_INV);
#ifdef PULL
    const uint32_t c_local = get_read_ptr(CB_CL), inv_local = get_read_ptr(CB_INVL);   // where leaders keep them
#endif
#ifdef MCAST
    const uint32_t mine = get_arg_val<uint32_t>(2);
    noc_semaphore_set(semaphore(5), 1);                                // the value the broadcasts send
#endif

    // ---- 1. the controller partial to its leader
    cb_wait_front(CB_PART, 1);
    const uint32_t part = get_read_ptr(CB_PART);
    const uint32_t leader = STRIPES * n;
    noc_async_write(part, worker(j, leader, recv + s * BLOCK), F32_ROW);
    noc_async_write(part + F32_FACE1, worker(j, leader, recv + s * BLOCK + F32_ROW), F32_ROW);
    noc_async_write_barrier();
    cb_pop_front(CB_PART, 1);
    noc_semaphore_inc(worker(j, leader, get_semaphore(0)), 1);
    noc_async_atomic_barrier();

    // ---- 2. leaders: c's N-tile to every worker of the gate
    if (s == 0) {
        cb_reserve_back(CB_RECV, 2);
        arrivals(0, STRIPES);
        cb_push_back(CB_RECV, 2);
        cb_wait_front(CB_CL, 1);
        const uint32_t c = get_read_ptr(CB_CL);
        const uint32_t target = c_tiles + n * F32_TILE;
#ifdef MCAST
        broadcast(j, mine, c, target, F32_ROW, c + F32_ROW, target + F32_FACE1, F32_ROW, n == 0 ? 1 : 4);
#else
#ifndef PULL
        for (uint32_t i = 0; i < WORKERS; ++i) {
            noc_async_write(c, worker(j, i, target), F32_ROW);
            noc_async_write(c + F32_ROW, worker(j, i, target + F32_FACE1), F32_ROW);
        }
        noc_async_write_barrier();
#else
        (void)c;
        (void)target;
#endif
        for (uint32_t i = 0; i < WORKERS; ++i) {
            noc_semaphore_inc(worker(j, i, get_semaphore(1)), 1);
        }
        noc_async_atomic_barrier();
#endif
        cb_pop_front(CB_CL, 1);
    }

    // ---- 3. both halves of c
    cb_reserve_back(CB_C, 2);
#ifdef MCAST
    flagged(1);
    flagged(4);
#else
    arrivals(1, 2);
#ifdef PULL
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t leader_of_half = STRIPES * half, target = c_tiles + half * F32_TILE;
        noc_async_read(worker(j, leader_of_half, c_local), target, F32_ROW);
        noc_async_read(worker(j, leader_of_half, c_local + F32_ROW), target + F32_FACE1, F32_ROW);
    }
    noc_async_read_barrier();
#endif
#endif
    cb_push_back(CB_C, 2);

    // ---- 4. the norm partial to worker 0
    cb_wait_front(CB_NP, 1);
    noc_async_write(get_read_ptr(CB_NP), worker(j, 0, recvn + w * BLOCK), F32_ROW);
    noc_async_write_barrier();
    cb_pop_front(CB_NP, 1);
    noc_semaphore_inc(worker(j, 0, get_semaphore(2)), 1);
    noc_async_atomic_barrier();

    // ---- 5. worker 0: the inverse norm to every worker
    if (w == 0) {
        cb_reserve_back(CB_RECVN, 3);
        arrivals(2, WORKERS);
        cb_push_back(CB_RECVN, 3);
        cb_wait_front(CB_INVL, 1);
        const uint32_t inv = get_read_ptr(CB_INVL);
#ifdef MCAST
        broadcast(j, mine, inv, inv_tile, F32_ROW, 0, 0, 0, 3);
#else
#ifndef PULL
        for (uint32_t i = 0; i < WORKERS; ++i) {
            noc_async_write(inv, worker(j, i, inv_tile), F32_ROW);
        }
        noc_async_write_barrier();
#else
        (void)inv;
#endif
        for (uint32_t i = 0; i < WORKERS; ++i) {
            noc_semaphore_inc(worker(j, i, get_semaphore(3)), 1);
        }
        noc_async_atomic_barrier();
#endif
        cb_pop_front(CB_INVL, 1);
    }

    // ---- 6. the inverse norm, then this worker's 64 output values
    cb_reserve_back(CB_INV, 1);
#ifdef MCAST
    flagged(3);
#else
    arrivals(3, 1);
#ifdef PULL
    noc_async_read(worker(j, 0, inv_local), inv_tile, F32_ROW);
    noc_async_read_barrier();
#endif
#endif
    cb_push_back(CB_INV, 1);
    cb_wait_front(CB_OUT, 2);
    const uint32_t o = get_read_ptr(CB_OUT);
    for (uint32_t t = 0; t < 2; ++t) {
        const uint32_t tile = 2 * w + t;
        noc_async_write(o + t * BF16_TILE, out.get_noc_addr(tile, 0), BF16_ROW);
        noc_async_write(o + t * BF16_TILE + BF16_FACE1, out.get_noc_addr(tile, BF16_FACE1), BF16_ROW);
    }
    noc_async_write_barrier();
    cb_pop_front(CB_OUT, 2);
}
