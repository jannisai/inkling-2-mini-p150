// SPDX-License-Identifier: MIT
// Exchange two histories of our packed proposal model. Original to this port.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t workers = get_compile_time_arg_val(0);
    constexpr uint32_t count = get_compile_time_arg_val(1);
    constexpr uint32_t tile = 2048;
    constexpr uint32_t depth = 16;
    const uint32_t worker = get_arg_val<uint32_t>(0);
    const uint32_t p = get_arg_val<uint32_t>(1);
    const uint32_t q = get_arg_val<uint32_t>(2);
    cb_reserve_back(0, 1);
    const uint32_t x = get_write_ptr(0);
    const uint32_t y = x + depth * tile;

    const InterleavedAddrGen<true> last{.bank_base_address = get_arg_val<uint32_t>(3), .page_size = tile};
    for (uint32_t t = worker; t < 72; t += workers) {
        const uint64_t pos = last.get_noc_addr(t);
        noc_async_read(pos, x, tile);
        noc_async_read_barrier();
        // Two BF16 values per word. Both rows are in the upper two faces.
        auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x);
        for (uint32_t face = 0; face < 256; face += 128) {
            for (uint32_t j = face; j < face + 8; ++j) {
                const uint32_t v = words[8 * p + j];
                words[8 * p + j] = words[8 * q + j];
                words[8 * q + j] = v;
            }
        }
        noc_async_write(x, pos, tile);
        noc_async_write_barrier();
    }

    // A worker owns a contiguous fragment of each K or V slab.
    for (uint32_t k = 0; k < count; ++k) {
        const InterleavedAddrGen<true> data{
            .bank_base_address = get_arg_val<uint32_t>(4 + 2 * k), .page_size = tile};
        const uint32_t stride = get_arg_val<uint32_t>(5 + 2 * k);
        const uint32_t stop = (worker + 1) * stride / workers;
        for (uint32_t start = worker * stride / workers; start < stop; start += depth) {
            const uint32_t n = stop - start < depth ? stop - start : depth;
            const uint32_t a = p * stride + start;
            const uint32_t b = q * stride + start;
            for (uint32_t j = 0; j < n; ++j) {
                noc_async_read(data.get_noc_addr(a + j), x + j * tile, tile);
                noc_async_read(data.get_noc_addr(b + j), y + j * tile, tile);
            }
            noc_async_read_barrier();
            for (uint32_t j = 0; j < n; ++j) {
                noc_async_write(x + j * tile, data.get_noc_addr(b + j), tile);
                noc_async_write(y + j * tile, data.get_noc_addr(a + j), tile);
            }
            noc_async_write_barrier();
        }
    }
}
