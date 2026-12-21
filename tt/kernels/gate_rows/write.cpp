// SPDX-License-Identifier: MIT
//
// gate_rows writer: worker w (0..35) of gate j, rows 0 .. ROWS-1 (GATE_ROWS). See gate_rows.py. gate_group's PULL
// writer (tt/kernels/gate_group/write.cpp) for several rows:
//
//   1. its controller partial to its leader n (worker 18 n): per position p one 256-byte block of four face rows
//      (row 2p of faces 0 and 1, then row 2p+1 of faces 0 and 1), block s of the leader's receive pages 2p, 2p+1
//   2. leaders: wait for the 18 senders, hand the pages over; once the compute kernel has the sums of every position
//      (CB_CL page p: face rows 0..3 = row 2p's c in two halves, then row 2p+1's), tell every worker of the gate
//   3. wait for both leaders, then read every row's c from their pages into row r of CB_C's two tiles
//   4. its norm sums to worker 0: per band b (rows 4b .. 4b+3, face 0 of CB_NP) block w of worker 0's receive pages
//      3b .. 3b+2
//   5. worker 0: wait for the 36, hand them over; once the inverse norms of every band are in CB_INVL (page b: face
//      rows 0..3 = rows 4b .. 4b+3), tell every worker
//   6. read the inverse norms into rows 0..R-1 of CB_INV, each row's column-0 value (the one gate_group uses for its
//      row) over its 32 columns, then write row r of output tiles 2w, 2w+1 (bfloat16) to row r's output
//
// Semaphores: 0 senders at a leader, 1 leaders at a worker, 2 norm senders at worker 0, 3 the inverse norms. The
// buffers that receive (CB_RECV, CB_RECVN) and those read by the others (CB_CL, CB_INVL) have the same address on
// every worker until their first reserve; none is filled twice.
// Compile-time args: TensorAccessorArgs of the outputs
// Common runtime args: per gate its 36 workers' NoC x | y << 16, then per row its output's address
// Runtime args:      0 w, 1 the gate j
// Defines:           GATE_ROWS

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t CB_PART = 2, CB_RECV = 3, CB_CL = 4, CB_C = 5, CB_NP = 10, CB_RECVN = 11, CB_INVL = 12;
constexpr uint32_t CB_INV = 13, CB_OUT = 15;
constexpr auto out_args = TensorAccessorArgs<0>();
constexpr uint32_t ROWS = GATE_ROWS;
#ifdef GATE_ROUTER_ROWS
static_assert((ROWS == 32 && GATE_ROUTER_ROWS > 16 && GATE_ROUTER_ROWS <= 32) ||
              (ROWS <= 16 && GATE_ROUTER_ROWS == ROWS));
constexpr uint32_t OUTPUT_WORDS = 1;
#elif defined(GATE_PANEL_OUTPUT)
constexpr uint32_t OUTPUT_WORDS = (ROWS+15)/16;
#else
constexpr uint32_t OUTPUT_WORDS = ROWS;
#endif
constexpr uint32_t POSITIONS = (ROWS + 1) / 2, BANDS = (ROWS + 3) / 4;
constexpr uint32_t C_LEADERS = GATE_FAN ? POSITIONS : 1;
constexpr uint32_t N_LEADERS = GATE_FAN ? BANDS : 1;
constexpr uint32_t PAIRS_HERE = POSITIONS / C_LEADERS, NORMS_HERE = BANDS / N_LEADERS;
constexpr uint32_t STRIPES = 18, WORKERS = 36;
#ifdef GATE_SPLIT
constexpr auto uh_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
constexpr auto um_args = TensorAccessorArgs<uh_args.next_compile_time_args_offset()>();
constexpr uint32_t PLACES = WORKERS / 2, PER_GATE = PLACES + OUTPUT_WORDS + 2 * ROWS;
constexpr uint32_t CLOCK_CT = um_args.next_compile_time_args_offset();
#elif defined(GATE_WRITER_M)
constexpr auto m_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
constexpr uint32_t PLACES = WORKERS / 2, PER_GATE = PLACES + OUTPUT_WORDS + ROWS;
constexpr uint32_t CLOCK_CT = m_args.next_compile_time_args_offset();
#else
constexpr uint32_t PLACES = WORKERS, PER_GATE = PLACES + OUTPUT_WORDS;
constexpr uint32_t CLOCK_CT = out_args.next_compile_time_args_offset();
#endif
constexpr uint32_t F32_TILE = 4096, F32_FACE1 = 1024, F32_ROW = 64, BLOCK = 256;
constexpr uint32_t BF16_TILE = 2048, BF16_FACE1 = 512, BF16_ROW = 32;
constexpr uint32_t physical_row(uint32_t r) { return r + (ROWS > 16 ? (r / 16)*16 : 0); }
static_assert(ROWS >= 1 && ROWS <= 32, "gate_rows: 1 to 32 rows");

inline uint64_t worker(uint32_t j, uint32_t i, uint32_t address) {
#if defined(GATE_SPLIT) || defined(GATE_WRITER_M)
    const uint32_t packed = get_common_arg_val<uint32_t>(PER_GATE * j + i / 2);
    const uint32_t xy = packed >> ((i % 2) * 16);
    return get_noc_addr(xy & 255, (xy >> 8) & 255, address);
#else
    const uint32_t xy = get_common_arg_val<uint32_t>(PER_GATE * j + i);
    return get_noc_addr(xy & 0xffff, xy >> 16, address);
#endif
}

inline volatile tt_l1_ptr uint32_t* semaphore(uint32_t id) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id));
}

// Wait for `count` arrivals on a local semaphore, then reset it for the next launch.
inline void arrivals(uint32_t id, uint32_t count) {
    noc_semaphore_wait(semaphore(id), count);
    noc_semaphore_set(semaphore(id), 0);
}
}  // namespace

void kernel_main() {
#ifdef GATE_CLOCK
    uint32_t stamp[16] = {get_timestamp_32b()};
#define MARK(i) stamp[i] = get_timestamp_32b()
#else
#define MARK(i)
#endif
    const uint32_t w = get_arg_val<uint32_t>(0), j = get_arg_val<uint32_t>(1);
    const uint32_t s = w % STRIPES, n = w / STRIPES;
    // The buffers below have the same address on every worker of the program until their first reserve.
    const uint32_t recv = get_write_ptr(CB_RECV), recvn = get_write_ptr(CB_RECVN);
    const uint32_t c_tiles = get_write_ptr(CB_C), inv_tile = get_write_ptr(CB_INV);
    const uint32_t c_local = get_read_ptr(CB_CL), inv_local = get_read_ptr(CB_INVL);   // where leaders keep them

#ifdef GATE_SPLIT
    // The reader owns CB_X, including reserve and push. Use the idle
    // output processor and its NoC for columns 4..7 of each stripe.
    constexpr uint32_t CB_X = 0;
    const uint32_t x = get_write_ptr(CB_X);
    const uint32_t base = j * PER_GATE + PLACES + OUTPUT_WORDS;
    for (uint32_t step = 0; step < 4; ++step) {
#ifdef GATE_STAGGER
        const uint32_t i = 4 + ((step + w + j * 3u) & 3u);
#else
        const uint32_t i = 4 + step;
#endif
        const uint32_t k = 8 * (s % 9) + i;
        for (uint32_t r = 0; r < ROWS; ++r) {
            const uint32_t addr = get_common_arg_val<uint32_t>(base + r * 2 + s / 9);
            const uint64_t src = (s < 9) ? TensorAccessor(uh_args, addr, F32_TILE).get_noc_addr(k)
                                         : TensorAccessor(um_args, addr, F32_TILE).get_noc_addr(k);
            const uint32_t dest = x + i * F32_TILE + r * F32_ROW;
            noc_async_read(src, dest, F32_ROW);
            noc_async_read(src + F32_FACE1, dest + F32_FACE1, F32_ROW);
        }
    }
    noc_async_read_barrier();
    noc_semaphore_set(semaphore(4), 1);
#endif
#ifdef GATE_WRITER_M
    // The reader owns CB_HM. Its last two tiles hold the raw messages.
    // Issue them on the other NoC before the partial matmul is ready.
    constexpr uint32_t CB_HM = 8;
    const uint32_t dst = get_write_ptr(CB_HM) + 2 * F32_TILE;
    const uint32_t first = j * PER_GATE + PLACES + OUTPUT_WORDS;
    const uint32_t initial = get_common_arg_val<uint32_t>(first);
    for (uint32_t t = 0; t < 2; ++t) {
        const auto src = TensorAccessor(m_args, initial, F32_TILE).get_noc_addr(2 * w + t);
        const uint32_t delta = static_cast<uint32_t>(src) - initial;
        noc_async_read_one_packet_set_state(src, F32_ROW);
        for (uint32_t r = 0; r < ROWS; ++r) {
            const uint32_t addr = delta + get_common_arg_val<uint32_t>(first + r);
            const uint32_t to = dst + t * F32_TILE + physical_row(r) * F32_ROW;
            noc_async_read_one_packet_with_state(addr, to);
            noc_async_read_one_packet_with_state(addr + F32_FACE1, to + F32_FACE1);
        }
    }
#endif
    // ---- 1. the controller partial to its leader, a block per position
    cb_wait_front(CB_PART, 1);
    const uint32_t part = get_read_ptr(CB_PART);
    MARK(1);
    for (uint32_t p = 0; p < POSITIONS; ++p) {
        const uint32_t leader = STRIPES * n + p / PAIRS_HERE;
        const uint32_t block = recv + 2 * (p % PAIRS_HERE) * F32_TILE + s * BLOCK;
        for (uint32_t q = 0; q < 2; ++q) {
            const uint32_t row = physical_row(2 * p + q) * F32_ROW;
            noc_async_write(part + row, worker(j, leader, block + 2 * q * F32_ROW), F32_ROW);
            noc_async_write(part + F32_FACE1 + row, worker(j, leader, block + (2 * q + 1) * F32_ROW), F32_ROW);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(CB_PART, 1);
    for (uint32_t i = 0; i < C_LEADERS; ++i) {
        noc_semaphore_inc(worker(j, STRIPES * n + i, get_semaphore(0)), 1);
    }
    MARK(2);
    noc_async_atomic_barrier();
#ifdef GATE_WRITER_M
    noc_async_read_barrier();
    noc_semaphore_set(semaphore(4), 1);
#endif

    // ---- 2. leaders: the sums of every position, then every worker told
    if (s < C_LEADERS) {
        cb_reserve_back(CB_RECV, 2 * PAIRS_HERE);
        arrivals(0, STRIPES);
        MARK(3);
        cb_push_back(CB_RECV, 2 * PAIRS_HERE);
        cb_wait_front(CB_CL, PAIRS_HERE);
        MARK(4);
        for (uint32_t i = 0; i < WORKERS; ++i) {
            noc_semaphore_inc(worker(j, i, get_semaphore(1)), 1);
        }
        noc_async_atomic_barrier();
        cb_pop_front(CB_CL, PAIRS_HERE);
    }

    // ---- 3. every row's c from both leaders
    cb_reserve_back(CB_C, 2);
    arrivals(1, 2 * C_LEADERS);
    MARK(5);
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t target = c_tiles + half * F32_TILE;
        for (uint32_t r = 0; r < ROWS; ++r) {
            const uint32_t from = STRIPES * half + (r / 2) / PAIRS_HERE;
            const uint32_t page = c_local + ((r / 2) % PAIRS_HERE) * F32_TILE + 2 * (r % 2) * F32_ROW;
            noc_async_read(worker(j, from, page), target + physical_row(r) * F32_ROW, F32_ROW);
            noc_async_read(worker(j, from, page + F32_ROW), target + F32_FACE1 + physical_row(r) * F32_ROW, F32_ROW);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_C, 2);
    MARK(6);

    // ---- 4. the norm sums to worker 0, a block per band
    cb_wait_front(CB_NP, 1);
    MARK(7);
    const uint32_t sums = get_read_ptr(CB_NP);
    for (uint32_t b = 0; b < BANDS; ++b) {
        noc_async_write(sums + b * BLOCK, worker(j, b / NORMS_HERE, recvn + 3 * (b % NORMS_HERE) * F32_TILE + w * BLOCK), BLOCK);
    }
    noc_async_write_barrier();
    cb_pop_front(CB_NP, 1);
    for (uint32_t i = 0; i < N_LEADERS; ++i) {
        noc_semaphore_inc(worker(j, i, get_semaphore(2)), 1);
    }
    MARK(8);
    noc_async_atomic_barrier();

    // ---- 5. worker 0: the inverse norms of every band, then every worker told
    if (w < N_LEADERS) {
        cb_reserve_back(CB_RECVN, 3 * NORMS_HERE);
        arrivals(2, WORKERS);
        MARK(9);
        cb_push_back(CB_RECVN, 3 * NORMS_HERE);
        cb_wait_front(CB_INVL, NORMS_HERE);
        MARK(10);
        for (uint32_t i = 0; i < WORKERS; ++i) {
            noc_semaphore_inc(worker(j, i, get_semaphore(3)), 1);
        }
        noc_async_atomic_barrier();
        cb_pop_front(CB_INVL, NORMS_HERE);
    }

    // ---- 6. the inverse norms into the tile, then row r of the output tiles to row r's output
    cb_reserve_back(CB_INV, 1);
    arrivals(3, N_LEADERS);
    MARK(11);
    for (uint32_t b = 0; b < BANDS; ++b) {
        noc_async_read(worker(j, b / NORMS_HERE, inv_local + (b % NORMS_HERE) * F32_TILE), inv_tile + physical_row(4*b) * F32_ROW, BLOCK);
    }
    noc_async_read_barrier();
    // Every lane of a row holds that row's sum, added in another order lane by lane; gate_group takes the value in
    // column 0 (read_tile_value(CB_INV, 0, 0)) for the whole row, and so does every row here.
    invalidate_l1_cache();
    MARK(12);
    {
        volatile tt_l1_ptr uint32_t* inv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inv_tile);
        constexpr uint32_t ROW_WORDS = F32_ROW / sizeof(uint32_t), FACE_WORDS = F32_FACE1 / sizeof(uint32_t);
        for (uint32_t r = 0; r < ROWS; ++r) {
            const uint32_t value = inv[physical_row(r) * ROW_WORDS];
            for (uint32_t i = 0; i < ROW_WORDS; ++i) {
                inv[physical_row(r) * ROW_WORDS + i] = value;
                inv[FACE_WORDS + physical_row(r) * ROW_WORDS + i] = value;
            }
        }
    }
    cb_push_back(CB_INV, 1);
    MARK(13);
    cb_wait_front(CB_OUT, 2);
    MARK(14);
    const uint32_t o = get_read_ptr(CB_OUT);
#if defined(GATE_ROUTER_ROWS) && GATE_ROUTER_ROWS <= 16
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(PER_GATE*j+PLACES), BF16_TILE);
    // Mirror row_matrix's even rows. Padded lanes are private and ignored.
    for (uint32_t t = 0; t < 2; ++t) {
        const uint64_t base = out.get_noc_addr(2*w+t);
        for (uint32_t r = 0; r < ROWS; ++r) {
            const uint32_t from = o + t*BF16_TILE + physical_row(r)*BF16_ROW;
            const uint64_t to = base + (r & 7)*64 + (r >> 3)*1024;
            noc_async_write(from, to, BF16_ROW);
            noc_async_write(from+BF16_FACE1, to+BF16_FACE1, BF16_ROW);
        }
    }
#elif defined(GATE_ROUTER_ROWS)
    // The producer already computed the even / odd row order of row_matrix.
    // Zero dummy lanes, including both 16-column halves of the final tile.
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(PER_GATE*j+PLACES), BF16_TILE);
    for (uint32_t t = 0; t < 2; ++t) {
        const uint32_t src = o + t * BF16_TILE;
        for (uint32_t r = GATE_ROUTER_ROWS; r < 32; ++r) {
            const uint32_t skip = physical_row(2*(r-16) + 1) * BF16_ROW;
            auto* zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + skip);
            for (uint32_t i=0; i<BF16_ROW/4; ++i) {
                zero[i] = 0;
                zero[BF16_FACE1/4+i] = 0;
            }
        }
        noc_async_write(src, out.get_noc_addr(2*w+t), BF16_TILE);
    }
#elif defined(GATE_PANEL_OUTPUT)
    // A face contains all 16 rows of an input half. The paired projection
    // reads two independent upper faces. Leave padding owned by row_io.
    for (uint32_t part = 0; part < OUTPUT_WORDS; ++part) {
        const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(PER_GATE*j+PLACES+part), BF16_TILE);
        const uint32_t left = ROWS-16*part;
        const uint32_t bytes = (left < 16 ? left : 16)*BF16_ROW;
        for (uint32_t t=0; t<2; ++t) {
            const uint32_t from = o+t*BF16_TILE+part*(BF16_TILE/2);
            noc_async_write(from, out.get_noc_addr(2*w+t, 0), bytes);
            noc_async_write(from+BF16_FACE1, out.get_noc_addr(2*w+t, BF16_FACE1), bytes);
        }
    }
#else
    for (uint32_t r = 0; r < ROWS; ++r) {
        const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(PER_GATE * j + PLACES + r), BF16_TILE);
        for (uint32_t t = 0; t < 2; ++t) {
            const uint32_t tile = 2 * w + t, from = o + t * BF16_TILE + physical_row(r) * BF16_ROW;
            noc_async_write(from, out.get_noc_addr(tile, 0), BF16_ROW);
            noc_async_write(from + BF16_FACE1, out.get_noc_addr(tile, BF16_FACE1), BF16_ROW);
        }
    }
#endif
    noc_async_write_barrier();
    cb_pop_front(CB_OUT, 2);
#ifdef GATE_CLOCK
    MARK(15);
    constexpr auto clock_args = TensorAccessorArgs<CLOCK_CT>();
    const auto records = TensorAccessor(clock_args, get_arg_val<uint32_t>(2), 64);
    const uint32_t record = get_write_ptr(16);
    auto* data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(record);
    for (uint32_t i = 0; i < 16; ++i) data[i] = stamp[i];
    noc_async_write(record, records.get_noc_addr(WORKERS * j + w), 64);
    noc_async_write_barrier();
#endif
}
