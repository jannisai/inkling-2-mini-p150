// SPDX-License-Identifier: MIT
//
// row_tail, first data-movement kernel of a worker: the constant vectors and the first half of the row pieces in,
// the tiles that arrive from other workers handed to the compute kernel, the first half of the results out.
// See compute.cpp for the program and layout.hpp for the buffer and the argument list.
//
// Compile-time args: 0 shards, 1 entries, then TensorAccessorArgs of a float32 row, then of the bfloat16 row
//                    (TAIL_STAMPS: then of the record tensor)
// Runtime args:      layout.hpp, namespace arg
// Defines:           TAIL_SKIP, TAIL_FINAL, TAIL_UNIT, TAIL_NORMALIZED, TAIL_BF16, TAIL_BANKED, TAIL_SEQUENCE
//                    TAIL_STAMPS (measurement): the wall clock at nine points goes to record 2 * rank:
//                    0 start, 1 this half of the pieces in, 2 input handed to the compute kernel, 3 / 5 all totals
//                    at worker 0 (rounds 1 and 2), 4 / 6 scalars back, 7 results ready, 8 results written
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
    const uint32_t first = rank * SPAN, mine = first + HALF;
    const auto spans = [&](uint32_t argument) { return TensorAccessor(row_args, get_arg_val<uint32_t>(argument), TILE); };

    cb_reserve_back(CB_IN, 8);
    const uint32_t in = get_write_ptr(CB_IN);
    const auto taps = spans(arg::TAPS);
    for (uint32_t j = 0; j < 4; ++j) {
        noc_async_read(taps.get_noc_addr(4 * rank + j), in + tap(j), VECTOR);
    }
    noc_async_read(spans(arg::QUERY).get_noc_addr(rank), in + Q, VECTOR);
#ifdef TAIL_FINAL
    noc_async_read(spans(arg::WEIGHT).get_noc_addr(rank), in + W, VECTOR);
#endif
    Row rows[MAX_ROWS];
    each_piece(row_args, rows, input_rows(rows, in, entries), first, first, mine, false);
    noc_async_read_barrier();
    history_read(3);
    MARK(1);
    auto* both = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(both, 1);                  // the other processor's half of the pieces
    noc_semaphore_set(both, 0);
    cb_push_back(CB_IN, 8);
    MARK(2);
    if (history_free(3)) {
        history_rows(rows, in);
        each_piece(row_args, rows, HISTORY_WRITES, first, first, mine, true);
    }
#ifdef TAIL_ARCHIVE
    const uint32_t lag = get_arg_val<uint32_t>(40);
    if (lag) {
        rows[0] = {get_arg_val<uint32_t>(arg::HISTORY), lag*PIECE, in+X};
        each_piece(row_args, rows, 1, first, first, mine, true);
    }
#endif

    // Tiles from other workers: totals arrive at worker 0, scalars at every worker.
    auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    auto* answered = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    for (uint32_t round = 0; round < ROUNDS; ++round) {
#ifdef TAIL_EXCHANGE
        if (rank == 0 || round == 1) {
#else
        if (rank == 0) {
#endif
            cb_reserve_back(CB_RECV, 1);
            noc_semaphore_wait(arrived, shards);
            noc_semaphore_set(arrived, 0);
            cb_push_back(CB_RECV, 1);
            MARK(3 + 2 * round);
        }
#ifdef TAIL_EXCHANGE
        if (round == 1) continue;
#endif
        cb_reserve_back(CB_COEF, 1);
        noc_semaphore_wait(answered, 1);
        noc_semaphore_set(answered, 0);
        cb_push_back(CB_COEF, 1);
        MARK(4 + 2 * round);
    }

    // The first half of the results. write.cpp owns the buffers and frees them after this processor's signal.
    cb_wait_front(CB_RES, 1);
    cb_wait_front(CB_H, 1);
    MARK(7);
    each_piece(row_args, rows, output_rows(rows, get_read_ptr(CB_RES), get_read_ptr(CB_H)), first, first, mine, true);
#ifdef TAIL_BF16
    write_half_row(TensorAccessor(h_args, get_arg_val<uint32_t>(arg::OUT), TILE / 2), first, first, mine, get_read_ptr(CB_H));
#endif
    noc_async_write_barrier();
#ifdef TAIL_SEQUENCE
    noc_async_atomic_barrier();                  // the history_read signal
#endif
#ifdef TAIL_STAMPS
    MARK(8);
    // The scalar buffer is free by now: the compute kernel took its tile before it produced the results.
    constexpr auto stamp_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    auto* record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_COEF));
    for (uint32_t i = 0; i < STAMPS; ++i) {
        record[i] = stamp[i];
    }
    noc_async_write(get_write_ptr(CB_COEF), TensorAccessor(stamp_args, get_arg_val<uint32_t>(arg::RECORDS), 4 * STAMPS).get_noc_addr(2 * rank),
                    4 * STAMPS);
    noc_async_write_barrier();
#endif
    noc_semaphore_set(both, 1);
}
