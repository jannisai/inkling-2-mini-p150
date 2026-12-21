// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto oa = TensorAccessorArgs<0>();
    const auto output = TensorAccessor(oa,get_arg_val<uint32_t>(0),4096);
    const uint32_t column=get_arg_val<uint32_t>(1),stripe=get_arg_val<uint32_t>(2);
    const uint32_t x=get_arg_val<uint32_t>(3),y=get_arg_val<uint32_t>(4);
#ifdef SLOT_SUM
    // Partial 2 * stripe + j goes to the block of that number in the leader's receive tiles: 256 bytes per block,
    // the face-0 piece on its first face row and the face-1 piece on the second (see math.cpp).
#ifdef REQUEST_ROWS
#error "controller_triplet: the slot sum carries one request row"
#endif
    constexpr uint32_t place = 256, second = 64, tiles = 3;
#else
    constexpr uint32_t place = 4096, second = 1024, tiles = 36;
#endif
    const uint64_t target=get_noc_addr(x,y,get_write_ptr(3)+stripe*2*place);
#ifdef REQUEST_ROWS
    constexpr uint32_t row_bytes = 64*REQUEST_ROWS;
#else
    constexpr uint32_t row_bytes = 64;
#endif
    cb_wait_front(2,2);
    for (uint32_t j=0;j<2;++j) {
        uint32_t source=get_read_ptr(2)+j*4096;
        noc_async_write(source,target+j*place,row_bytes);
        noc_async_write(source+1024,target+j*place+second,row_bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(2,2);
    noc_semaphore_inc(get_noc_addr(x,y,get_semaphore(0)),1);
    noc_async_atomic_barrier();
    if (stripe!=0) return;
    cb_reserve_back(3,tiles);
    auto* semaphore=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(semaphore,18);
    noc_semaphore_set(semaphore,0);
    cb_push_back(3,tiles);
    cb_wait_front(2,1);
    noc_async_write(get_read_ptr(2),output.get_noc_addr(column,0),64);
    noc_async_write(get_read_ptr(2)+second,output.get_noc_addr(column,1024),64);
#ifdef REQUEST_ROWS
    for (uint32_t r=1; r<REQUEST_ROWS; ++r) {
        const auto row=TensorAccessor(oa,get_arg_val<uint32_t>(5+r-1),4096);
        noc_async_write(get_read_ptr(2)+r*64,row.get_noc_addr(column),64);
        noc_async_write(get_read_ptr(2)+1024+r*64,row.get_noc_addr(column,1024),64);
    }
#endif
    noc_async_write_barrier();
    cb_pop_front(2,1);
}
