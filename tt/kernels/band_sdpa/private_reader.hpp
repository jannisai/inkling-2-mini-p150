// SPDX-License-Identifier: Apache-2.0
// Read a head's consecutive token rows from a block-major private KV cache.
// The first logical key page supplies the attention sink. Its physical page stays zero.
#pragma once
template<uint32_t heads, uint32_t width, uint32_t page_rows, uint32_t pages,
         uint32_t tile_bytes, bool transposed, typename Accessor>
FORCE_INLINE void ink_read_pages(const Accessor& accessor, uint32_t cb_id, uint32_t head,
        uint32_t first, uint32_t valid, uint32_t rows, uint32_t barrier, uint32_t& page_tag) {
    Noc noc;
    CircularBuffer cb(cb_id);
    cb.reserve_back(rows * width);
    const uint32_t base = cb.get_write_ptr();
    uint32_t pending = 0;
#ifdef INK_PAGE_MAP_CB
    constexpr auto map_args = TensorAccessorArgs<INK_MAP_CT_ARG>();
    constexpr uint32_t stick_bytes = INK_MAP_ENTRIES * sizeof(uint32_t);
    const auto map = TensorAccessor(map_args, get_common_arg_val<uint32_t>(INK_MAP_RT_ARG), stick_bytes);
    const uint32_t scratch = get_write_ptr(INK_PAGE_MAP_CB);
    // Only this reader uses this scratch CB. K and V consult the same
    // mapping for every head. The tag is local to one kernel invocation.
#ifdef INK_MAP_HOLD
    uint32_t& loaded_stick = page_tag;
#else
    uint32_t loaded_stick = ~0u;
#endif
#endif
    for (uint32_t r=0; r<rows; ++r) {
        const uint32_t logical = (first+r) / page_rows;
#ifdef INK_PAGE_MAP_CB
        // Pooled verification appends one writable scratch page per
        // slot after the immutable zero page. Never use the last physical
        // page as the attention sink in this layout.
        static_assert(INK_MAP_ZERO_PAGE > 0 && INK_MAP_ZERO_PAGE < pages);
        uint32_t physical = INK_MAP_ZERO_PAGE;
        if (logical && r < valid && (logical-1)/INK_MAP_ENTRIES < get_common_arg_val<uint32_t>(INK_MAP_RT_ARG + 1)) {
            const uint32_t entry = logical-1;
            const uint32_t stick = entry / INK_MAP_ENTRIES;
            if (stick != loaded_stick) {
                noc_async_read(map.get_noc_addr(stick), scratch, stick_bytes);
                noc_async_read_barrier();
                invalidate_l1_cache();
                loaded_stick = stick;
            }
            auto* page_ids = reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(scratch);
            physical = page_ids[entry % INK_MAP_ENTRIES];
        }
#else
        const uint32_t physical = logical ? logical-1 : pages-1;
#endif
        const uint32_t id = ((physical*heads+head)*page_rows+(first+r)%page_rows)*width;
        for (uint32_t c=0; c<width; ++c) {
            const uint32_t offset = (transposed ? c*rows+r : r*width+c)*tile_bytes;
            if (r < valid) {
                noc.async_read(accessor,CoreLocalMem<uint32_t>(base+offset),tile_bytes,{.page_id=id+c},{});
                if (++pending == barrier) {
                    noc.async_read_barrier();
                    pending=0;
                }
            } else {
                fill_zeros_async(noc,cb_id,tile_bytes,offset);
            }
        }
    }
    noc.async_read_barrier();
    noc.async_write_barrier();
    cb.push_back(rows * width);
}
