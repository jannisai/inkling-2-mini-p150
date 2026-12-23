// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

// The writer of the softcap program in its greedy form (logit_softcap.greedy_step, INKLING_DEVICE_GREEDY): instead of
// writing the logits of the one decoded row, it finds their argmax and writes the inputs of the next decode step.
//
// The compute kernel hands over one job at a time as before (16 vocabulary tiles; the row's 16 + 16 float32 values of
// tile t at bytes 256 t and 256 t + 128 of the page). A worker scans its jobs in the order of the vocabulary and keeps
// the first largest value, by a key that orders float32 values as numbers: -0 counts as +0, a NaN above everything
// (both as torch.argmax treats them), and indices at or past the vocabulary width are skipped. It puts (key, index)
// into slot w of CB 3 on worker 0 and increments worker 0's semaphore 0. Worker 0 takes the first largest key in
// worker order, which keeps the lowest index of equal values because the workers' jobs follow each other. Then it
// writes the token into the output and into the token input of the next step, the position plus one, and, with
// RING, the sliding ring's metadata for the next position as tt/long_context.py decode_pages gives it: pages
// [first, first+1, ...] mod R at 0..R-1 and the position within them at L-1. Its next position is one more, unless
// that reaches R * B: then the oldest page leaves (the pages turn left by one) and the position drops by B.
//
// Compile-time args: 0 tiles, 1 jobs per row, 2 vocabulary width, 3 workers, 4 ring pages R, 5 block size B, 6 length
// L of the ring metadata row (int32 values), then the accessor args of the token input, the position, the ring
// metadata (with RING) and the output token. Runtime args: 0 first job, 1 end, 2 worker index, 3 and 4 worker 0's NoC
// x and y, 5 token input, 6 position, 7 ring metadata, 8 output token (addresses).

namespace {

inline uint32_t order_key(uint32_t bits) {
    const uint32_t magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) {
        return 0xffffffffu;                                 // NaN
    }
    if (magnitude == 0) {
        return 0x80000000u;                                 // -0 and +0
    }
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

constexpr uint32_t round64(uint32_t bytes) { return (bytes + 63u) & ~63u; }

}  // namespace

void kernel_main() {
    constexpr uint32_t nt = get_compile_time_arg_val(0), blocks = get_compile_time_arg_val(1);
    constexpr uint32_t width = get_compile_time_arg_val(2), count = get_compile_time_arg_val(3);
#ifdef ROW_IDS
    // Verification and batched sampling need one winner per row. Independent
    // groups of workers share this program, with a leader per group.
    constexpr auto out_args = TensorAccessorArgs<4>();
#else
    constexpr uint32_t ring = get_compile_time_arg_val(4), block = get_compile_time_arg_val(5);
    constexpr uint32_t length = get_compile_time_arg_val(6);
    constexpr auto token_args = TensorAccessorArgs<7>();
    constexpr auto position_args = TensorAccessorArgs<token_args.next_compile_time_args_offset()>();
#ifdef RING
    constexpr auto ring_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<ring_args.next_compile_time_args_offset()>();
#else
    constexpr auto out_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
#endif
#endif

#ifdef DRAFT_MARGIN
    uint32_t runner = 0;
#ifdef DRAFT_PAIR
    uint32_t runner_index = 0;
#endif
#endif
    uint32_t best_key = 0, best_index = 0;                  // every value's key is above 0
    for (uint32_t job = get_arg_val<uint32_t>(0); job < get_arg_val<uint32_t>(1); ++job) {
        const uint32_t start = 16 * (job % blocks);
        cb_wait_front(2, 1);
        // The reader fetches aligned pairs. An odd row occupies the upper half.
#ifdef DRAFT_ODD
        const uint32_t src = get_read_ptr(2) + (((job / blocks) + 1) % 2) * 64;
#else
        const uint32_t src = get_read_ptr(2) + ((job / blocks) % 2) * 64;
#endif
        for (uint32_t t = 0; t < 16 && start + t < nt; ++t) {
            const uint32_t first = 32 * (start + t);
            const uint32_t valid = width - first < 32 ? width - first : 32;
            volatile tt_l1_ptr uint32_t* values = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + 256 * t);
            for (uint32_t c = 0; c < valid; ++c) {
                const uint32_t key = order_key(values[c < 16 ? c : c + 16]);
                if (key > best_key) {
#ifdef DRAFT_MARGIN
                    runner = best_key;
#ifdef DRAFT_PAIR
                    runner_index = best_index;
#endif
#endif
                    best_key = key;
                    best_index = first + c;
                }
#ifdef DRAFT_MARGIN
                else if (key > runner) {
                    runner = key;
#ifdef DRAFT_PAIR
                    runner_index = first + c;
#endif
                }
#endif
            }
        }
        cb_pop_front(2, 1);
    }

    const uint32_t worker = get_arg_val<uint32_t>(2);
    const uint32_t slots = get_write_ptr(3);
    volatile tt_l1_ptr uint32_t* mine = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + 16 * worker);
    mine[0] = best_key;
    mine[1] = best_index;
#ifdef DRAFT_MARGIN
    mine[2] = runner;
#ifdef DRAFT_PAIR
    mine[3] = runner_index;
#endif
#endif
    const uint32_t leader_x = get_arg_val<uint32_t>(3), leader_y = get_arg_val<uint32_t>(4);
    if (worker != 0) {
        noc_async_write(slots + 16 * worker, get_noc_addr(leader_x, leader_y, slots + 16 * worker), 16);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(leader_x, leader_y, get_semaphore(0)), 1);
        noc_async_atomic_barrier();
        return;
    }

    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(arrived, count - 1);
    noc_semaphore_set(arrived, 0);                          // for the next launch
#ifdef DRAFT_MARGIN
    uint32_t second = 0;
#ifdef DRAFT_PAIR
    uint32_t alternative = 0;
#endif
    invalidate_l1_cache();
#endif
    uint32_t key = 0, token = 0;
    for (uint32_t w = 0; w < count; ++w) {
        volatile tt_l1_ptr uint32_t* slot = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + 16 * w);
        if (slot[0] > key) {
#ifdef DRAFT_MARGIN
            second = key;
#ifdef DRAFT_PAIR
            alternative = token;
#endif
#endif
            key = slot[0];
            token = slot[1];
        }
#ifdef DRAFT_MARGIN
        else if (slot[0] > second) {
            second = slot[0];
#ifdef DRAFT_PAIR
            alternative = slot[1];
#endif
        }
        if (slot[2] > second) {
            second = slot[2];
#ifdef DRAFT_PAIR
            alternative = slot[3];
#endif
        }
#endif
    }

    // io: the token (64 bytes: its page and the page's alignment padding), the position, the ring metadata
    const uint32_t io = get_write_ptr(4);
#ifdef ROW_IDS
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(5), 64);
    const uint32_t row = get_arg_val<uint32_t>(6);
#ifdef TOKEN_MAP
    // Return the original vocabulary ID to both the Markov recurrence
    // and the caller. The target never sees a shortlist-relative token.
    constexpr auto map_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto map = TensorAccessor(map_args, get_arg_val<uint32_t>(7), 64);
#ifdef DRAFT_PAIR
    if (alternative / 16 != token / 16) {
        noc_async_read(map.get_noc_addr(alternative / 16), io, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        alternative = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(io)[alternative & 15];
        noc_async_read(map.get_noc_addr(token / 16), io, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
    } else {
        noc_async_read(map.get_noc_addr(token / 16), io, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        alternative = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(io)[alternative & 15];
    }
#else
    noc_async_read(map.get_noc_addr(token / 16), io, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
#endif
    token = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(io)[token & 15];
#endif
#else
    const auto token_in = TensorAccessor(token_args, get_arg_val<uint32_t>(5), 4);
    const auto position = TensorAccessor(position_args, get_arg_val<uint32_t>(6), 4);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(8), 64);
    noc_async_read(position.get_noc_addr(0), io + 64, 64);
#ifdef RING
    const auto metadata = TensorAccessor(ring_args, get_arg_val<uint32_t>(7), 4 * length);
    noc_async_read(metadata.get_noc_addr(0), io + 128, round64(4 * length));
#endif
#endif
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(io);
    words[0] = token;
    for (uint32_t i = 1; i < 16; ++i) {
        words[i] = 0;
    }
#ifdef DRAFT_MARGIN
    // The 64-byte result already has room for both score bit patterns.
    // Restore float bits only for finite softcapped values.
    words[1] = (key >> 31) ? (key ^ 0x80000000u) : ~key;
    words[2] = (second >> 31) ? (second ^ 0x80000000u) : ~second;
#ifdef DRAFT_PAIR
    words[3] = alternative;
#endif
#endif
#ifdef ROW_IDS
    noc_async_write(io, out.get_noc_addr(row), 64);
#else
    noc_async_write(io, out.get_noc_addr(0), 64);
    noc_async_write(io, token_in.get_noc_addr(0), 64);
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(io + 64);
    pos[0] = pos[0] + 1;
    noc_async_write(io + 64, position.get_noc_addr(0), 64);
#ifdef RING
    volatile tt_l1_ptr int32_t* meta = reinterpret_cast<volatile tt_l1_ptr int32_t*>(io + 128);
    int32_t local = meta[length - 1] + 1;
    if (local == static_cast<int32_t>(ring * block)) {
        local -= static_cast<int32_t>(block);
        const int32_t oldest = meta[0];
        for (uint32_t i = 0; i + 1 < ring; ++i) {
            meta[i] = meta[i + 1];
        }
        meta[ring - 1] = oldest;
    }
    meta[length - 1] = local;
    noc_async_write(io + 128, metadata.get_noc_addr(0), round64(4 * length));
#endif
#endif
    noc_async_write_barrier();
}
