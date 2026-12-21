// SPDX-License-Identifier: MIT
//
// row_tail, second data-movement kernel of a worker: the second half of the row pieces in, this worker's totals
// to worker 0 and (on worker 0) the scalars back to every worker, the second half of the results out.
// See compute.cpp for the program and layout.hpp for the buffer and the argument list.
//
// Compile-time args: 0 shards, 1 entries, then TensorAccessorArgs of a float32 row, then of the bfloat16 row
//                    (TAIL_STAMPS: then of the record tensor)
// Runtime args:      layout.hpp, namespace arg
// Defines:           TAIL_SKIP, TAIL_FINAL, TAIL_UNIT, TAIL_NORMALIZED, TAIL_BF16, TAIL_BANKED, TAIL_SEQUENCE
//                    TAIL_STAMPS (measurement): the wall clock at twelve points goes to record 2 * rank + 1:
//                    0 start, 1 this half of the pieces in, per round r (2 + 4r ..): totals ready, totals delivered,
//                    scalars ready and scalars delivered (worker 0), 10 results ready, 11 results written
#include "api/dataflow/dataflow_api.h"
#include "layout.hpp"

void kernel_main() {
    using namespace tail;
    constexpr uint32_t shards = get_compile_time_arg_val(0), entries = get_compile_time_arg_val(1);
    constexpr auto row_args = TensorAccessorArgs<2>();
    constexpr auto h_args = TensorAccessorArgs<row_args.next_compile_time_args_offset()>();
#ifdef TAIL_STAMPS
    uint32_t stamp[STAMPS] = {get_timestamp_32b()};
#define MARK(i) stamp[i] = get_timestamp_32b()
#else
#define MARK(i)
#endif
    const uint32_t rank = get_arg_val<uint32_t>(arg::RANK);
    const uint32_t first = rank * SPAN, mine = first + HALF, stop = first + SPAN;
    const auto worker = [&](uint32_t r, uint32_t address) {
        return get_noc_addr(get_arg_val<uint32_t>(arg::PLACES + 2 * r), get_arg_val<uint32_t>(arg::PLACES + 2 * r + 1), address);
    };

    // The reader kernel reserves the input buffer; both processors see the same base at the start of a program.
    const uint32_t in = get_write_ptr(CB_IN);
    Row rows[MAX_ROWS];
    each_piece(row_args, rows, input_rows(rows, in, entries), first, mine, stop, false);
    noc_async_read_barrier();
    history_read(4);
    MARK(1);
    auto* both = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_set(both, 1);                   // read.cpp hands the input to the compute kernel
    if (history_free(4)) {
        history_rows(rows, in);
        each_piece(row_args, rows, HISTORY_WRITES, first, mine, stop, true);
    }
#ifdef TAIL_ARCHIVE
    const uint32_t lag = get_arg_val<uint32_t>(40);
    if (lag) {
        rows[0] = {get_arg_val<uint32_t>(arg::HISTORY), lag*PIECE, in+X};
        each_piece(row_args, rows, 1, first, mine, stop, true);
    }
#endif

    for (uint32_t round = 0; round < ROUNDS; ++round) {
#ifdef TAIL_EXCHANGE
        if (round == 1) {
            // The first round's broadcast guarantees that rank 0 has
            // consumed CB_RECV and cleared the arrival semaphore. Each
            // other rank uses this receive buffer only in round two.
            cb_wait_front(CB_STAT, 1);
            const uint32_t dest = get_write_ptr(CB_RECV) + rank * TOTALS_BYTES;
            const uint32_t src = get_read_ptr(CB_STAT) + TOTALS;
            // Only the first 32 FP32 lanes hold a partial squared norm.
            for (uint32_t i = 0; i < shards; ++i) {
                noc_async_write(src, worker((rank + i) % shards, dest), 128);
            }
            noc_async_write_barrier();
            cb_pop_front(CB_STAT, 1);
            for (uint32_t i = 0; i < shards; ++i) {
                noc_semaphore_inc(worker((rank + i) % shards, get_semaphore(1)), 1);
            }
            noc_async_atomic_barrier();
            continue;
        }
#endif
        // This worker's totals into its place of worker 0's receive tile.
        cb_wait_front(CB_STAT, 1);
        MARK(2 + 4 * round);
        noc_async_write(get_read_ptr(CB_STAT) + TOTALS, worker(0, get_write_ptr(CB_RECV) + TOTALS_BYTES * rank), TOTALS_BYTES);
        noc_async_write_barrier();
        cb_pop_front(CB_STAT, 1);
        noc_semaphore_inc(worker(0, get_semaphore(1)), 1);
        noc_async_atomic_barrier();
        MARK(3 + 4 * round);
        if (rank == 0) {
            cb_wait_front(CB_COEFOUT, 1);
            MARK(4 + 4 * round);
            for (uint32_t r = 0; r < shards; ++r) {
                noc_async_write(get_read_ptr(CB_COEFOUT) + SCALARS, worker(r, get_write_ptr(CB_COEF) + SCALARS), SCALARS_BYTES);
            }
            noc_async_write_barrier();
            cb_pop_front(CB_COEFOUT, 1);
            for (uint32_t r = 0; r < shards; ++r) {
                noc_semaphore_inc(worker(r, get_semaphore(2)), 1);
            }
            noc_async_atomic_barrier();
            MARK(5 + 4 * round);
        }
    }

    cb_wait_front(CB_RES, 1);
    cb_wait_front(CB_H, 1);
    MARK(10);
    each_piece(row_args, rows, output_rows(rows, get_read_ptr(CB_RES), get_read_ptr(CB_H)), first, mine, stop, true);
#ifdef TAIL_BF16
    write_half_row(TensorAccessor(h_args, get_arg_val<uint32_t>(arg::OUT), TILE / 2), first, mine, stop, get_read_ptr(CB_H));
#endif
    noc_async_write_barrier();
#ifdef TAIL_STAMPS
    MARK(11);
    // The totals buffer is free by now.
    constexpr auto stamp_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    auto* record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_STAT));
    for (uint32_t i = 0; i < STAMPS; ++i) {
        record[i] = stamp[i];
    }
    noc_async_write(get_write_ptr(CB_STAT), TensorAccessor(stamp_args, get_arg_val<uint32_t>(arg::RECORDS), 4 * STAMPS).get_noc_addr(2 * rank + 1),
                    4 * STAMPS);
    noc_async_write_barrier();
#endif
    noc_semaphore_wait(both, 1);                  // the reader kernel's half is written
    noc_semaphore_set(both, 0);
    cb_pop_front(CB_RES, 1);
    cb_pop_front(CB_H, 1);
}
