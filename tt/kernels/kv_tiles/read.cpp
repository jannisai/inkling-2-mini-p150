// SPDX-License-Identifier: MIT
//
// kv_tiles reader: one worker of one cache (the K or the V cache of a group of rows: one request, or the rows of
// one sequence). See kv_tiles.py. Original to this repository.
//
// The worker takes the items [first, first + items) of its cache, item = 4 g + i (KV head g, dim tile i). For every
// item and every cache tile its rows land in (rows of one sequence share a tile until a 32-row boundary), in order:
//   CB_CACHE   the cache tile as stored (bf16, bfp8 or bfp4)
//   CB_STAGE   bf16: row pos % 32 of every row of the tile = head g's 32 values of dim tile i; other rows zero
//   CB_MASK    bf16: 1.0 in those rows, zero elsewhere
//   CB_ADDR    word 0: the cache tile's index (for the writer)
// First: CB_INFO word 0 = the tiles in all (for the compute kernel), CB_WINFO word 0 = the same (for the writer).
//
// Compile-time args: 0 block (64), 1 the page table's entries, 2 bytes of a K tile, 3 bytes of a V tile, then
//                    TensorAccessorArgs: K cache, V cache, pages, position, key row, value row
// Runtime args:      0 kind (0 K, 1 V), 1 cache address, 2 rows, 3 first item, 4 items,
//                    5.. per row: its K or V row's address, its position's address, its page table's address (rows of
//                    one sequence may each have their own table; they map the same pages)

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t CB_CACHE_K = 0, CB_CACHE_V = 1, CB_STAGE = 2, CB_MASK = 3, CB_INFO = 6, CB_WINFO = 7;
constexpr uint32_t CB_ADDR = 8, CB_SCRATCH = 9;
constexpr uint32_t BLOCK = get_compile_time_arg_val(0);
constexpr uint32_t ENTRIES = get_compile_time_arg_val(1);
constexpr uint32_t K_BYTES = get_compile_time_arg_val(2);
constexpr uint32_t V_BYTES = get_compile_time_arg_val(3);
constexpr auto k_args = TensorAccessorArgs<4>();
constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
constexpr auto pages_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
constexpr auto pos_args = TensorAccessorArgs<pages_args.next_compile_time_args_offset()>();
constexpr auto key_row = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
constexpr auto value_row = TensorAccessorArgs<key_row.next_compile_time_args_offset()>();

constexpr uint32_t MAX_ROWS = 8, KV = 8, HD_TILES = 4, BF16_TILE = 2048, STAGE_SLOTS = 2;
// Scratch (64-byte pieces): each row's position, each row's piece of the page table, and per row of a tile the two
// 64-byte blocks of its head's values (face 0 and face 1 rows g and g ^ 1: reads keep 64-byte alignment).
constexpr uint32_t AT_POS = 0, AT_PAGES = MAX_ROWS * 64, AT_ROWS = 2 * MAX_ROWS * 64;

typedef uint32_t __attribute__((may_alias)) word_t;
inline volatile tt_l1_ptr word_t* words(uint32_t address) {
    return reinterpret_cast<volatile tt_l1_ptr word_t*>(address);
}

// The byte offset of row r's first 16 values in a bf16 tile (faces 0/1 for rows 0..15, faces 2/3 below), and of
// its last 16 (one face further).
inline uint32_t row_offset(uint32_t r) { return (r / 16) * 1024 + (r % 16) * 32; }

inline void fill_row(uint32_t tile, uint32_t r, uint32_t value) {
    volatile tt_l1_ptr word_t* a = words(tile + row_offset(r));
    volatile tt_l1_ptr word_t* b = words(tile + row_offset(r) + 512);
    for (uint32_t x = 0; x < 8; ++x) {
        a[x] = value;
        b[x] = value;
    }
}

inline void zero_tile(uint32_t address) {
    for (uint32_t done = 0; done < BF16_TILE; done += MEM_ZEROS_SIZE) {
        const uint32_t left = BF16_TILE - done;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), address + done, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
}
}  // namespace

void kernel_main() {
    const uint32_t kind = get_arg_val<uint32_t>(0);
    const uint32_t tile_bytes = kind ? V_BYTES : K_BYTES;
    const uint32_t cb_cache = kind ? CB_CACHE_V : CB_CACHE_K;
    const auto k_cache = TensorAccessor(k_args, get_arg_val<uint32_t>(1), K_BYTES);
    const auto v_cache = TensorAccessor(v_args, get_arg_val<uint32_t>(1), V_BYTES);
    const uint32_t rows = get_arg_val<uint32_t>(2), first = get_arg_val<uint32_t>(3), items = get_arg_val<uint32_t>(4);
    constexpr uint32_t ROW_ARGS = 5, PER_ROW = 3;

    // ---- the rows' positions, then the page table entry of each
    cb_reserve_back(CB_SCRATCH, 1);
    const uint32_t scratch = get_write_ptr(CB_SCRATCH);
    for (uint32_t r = 0; r < rows; ++r) {
        const auto position = TensorAccessor(pos_args, get_arg_val<uint32_t>(ROW_ARGS + PER_ROW * r + 1));
        noc_async_read(position.get_noc_addr(0), scratch + AT_POS + r * 64, 4);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    uint32_t pos[MAX_ROWS];
    for (uint32_t r = 0; r < rows; ++r) {
        pos[r] = words(scratch + AT_POS + r * 64)[0];
        const uint32_t entry = pos[r] / BLOCK;
        const auto page_table = TensorAccessor(pages_args, get_arg_val<uint32_t>(ROW_ARGS + PER_ROW * r + 2));
        noc_async_read(page_table.get_noc_addr(0, (entry * 4) & ~63u), scratch + AT_PAGES + r * 64, 64);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    // Each row's cache tile (without head and dim tile) and its row in the tile; rows on one tile become one item.
    uint32_t base[MAX_ROWS], first_row[MAX_ROWS + 1];
    uint32_t tiles = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t entry = pos[r] / BLOCK;
        const uint32_t page = words(scratch + AT_PAGES + r * 64)[entry % 16];
        const uint32_t b = page * KV * (BLOCK / 32) + (pos[r] % BLOCK) / 32;   // tile row block, head 0
        if (tiles == 0 || base[tiles - 1] != b) {
            base[tiles] = b;
            first_row[tiles] = r;
            ++tiles;
        }
    }
    first_row[tiles] = rows;
    static_assert(ENTRIES > 0, "kv_tiles: a page table");

    cb_reserve_back(CB_INFO, 1);
    words(get_write_ptr(CB_INFO))[0] = items * tiles;
    cb_push_back(CB_INFO, 1);
    cb_reserve_back(CB_WINFO, 1);
    words(get_write_ptr(CB_WINFO))[0] = items * tiles;
    cb_push_back(CB_WINFO, 1);

    // ---- the staging and mask slots start zero; afterwards only the rows set last time are cleared again
    uint32_t stage_base = 0, mask_base = 0;
    uint32_t set_rows[STAGE_SLOTS][MAX_ROWS], set_count[STAGE_SLOTS] = {0, 0};
    for (uint32_t slot = 0; slot < STAGE_SLOTS; ++slot) {
        cb_reserve_back(CB_STAGE, slot + 1);
        cb_reserve_back(CB_MASK, slot + 1);
    }
    stage_base = get_write_ptr(CB_STAGE);
    mask_base = get_write_ptr(CB_MASK);
    for (uint32_t slot = 0; slot < STAGE_SLOTS; ++slot) {
        zero_tile(stage_base + slot * BF16_TILE);
        zero_tile(mask_base + slot * BF16_TILE);
    }
    noc_async_read_barrier();

    for (uint32_t item = first; item < first + items; ++item) {
        const uint32_t g = item / HD_TILES, i = item % HD_TILES;
        for (uint32_t t = 0; t < tiles; ++t) {
            const uint32_t tile = (base[t] + g * (BLOCK / 32)) * HD_TILES + i;
            cb_reserve_back(cb_cache, 1);
            cb_reserve_back(CB_STAGE, 1);
            cb_reserve_back(CB_MASK, 1);
            cb_reserve_back(CB_ADDR, 1);
            noc_async_read(kind ? v_cache.get_noc_addr(tile) : k_cache.get_noc_addr(tile), get_write_ptr(cb_cache),
                           tile_bytes);
            const uint32_t stage = get_write_ptr(CB_STAGE), mask = get_write_ptr(CB_MASK);
            const uint32_t slot = (stage - stage_base) / BF16_TILE;
            for (uint32_t k = 0; k < set_count[slot]; ++k) {
                fill_row(stage, set_rows[slot][k], 0);
                fill_row(mask, set_rows[slot][k], 0);
            }
            set_count[slot] = 0;
            // head g is row g of the row's tile i: its 16 + 16 values in faces 0 and 1
            for (uint32_t r = first_row[t]; r < first_row[t + 1]; ++r) {
                const uint32_t base = get_arg_val<uint32_t>(ROW_ARGS + PER_ROW * r);
                const auto addr = kind ? TensorAccessor(value_row, base, BF16_TILE).get_noc_addr(i)
                                       : TensorAccessor(key_row, base, BF16_TILE).get_noc_addr(i);
                const uint32_t at = scratch + AT_ROWS + (r - first_row[t]) * 128;
                const uint32_t offset = (g * 32) & ~63u;
                noc_async_read(addr + offset, at, 64);
                noc_async_read(addr + offset + 512, at + 64, 64);
            }
            words(get_write_ptr(CB_ADDR))[0] = tile;
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t r = first_row[t]; r < first_row[t + 1]; ++r) {
                const uint32_t target = pos[r] % 32;
                const uint32_t at = scratch + AT_ROWS + (r - first_row[t]) * 128 + (g % 2) * 32;
                volatile tt_l1_ptr word_t* a = words(stage + row_offset(target));
                volatile tt_l1_ptr word_t* b = words(stage + row_offset(target) + 512);
                for (uint32_t x = 0; x < 8; ++x) {
                    a[x] = words(at)[x];
                    b[x] = words(at + 64)[x];
                }
                fill_row(mask, target, 0x3f803f80u);                   // bf16 1.0 in every column
                set_rows[slot][set_count[slot]++] = target;
            }
            cb_push_back(cb_cache, 1);
            cb_push_back(CB_STAGE, 1);
            cb_push_back(CB_MASK, 1);
            cb_push_back(CB_ADDR, 1);
        }
    }
}
