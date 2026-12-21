// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t cols=get_compile_time_arg_val(0), slots=get_compile_time_arg_val(1);
    constexpr auto args=TensorAccessorArgs<2>();
    const auto out=TensorAccessor(args,get_arg_val<uint32_t>(0),2048);
    cb_reserve_back(3,1);
    const uint32_t stage=get_write_ptr(3);
    auto* dst=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
    // All output rows other than row zero are padding. Initialize once and overwrite only the active row.
    for (uint32_t i=0;i<512;++i) dst[i]=0;
    for (uint32_t job=get_arg_val<uint32_t>(1);job<get_arg_val<uint32_t>(2);++job) {
        cb_wait_front(2,1);
        auto* src=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(2));
        invalidate_l1_cache();
        for (uint32_t row=0;row<slots;++row) {
            for (uint32_t half=0;half<2;++half)
                for (uint32_t j=0;j<8;++j) dst[half*128+j]=src[half*128+row*16+j];
            noc_async_write(stage,out.get_noc_addr((job/cols*slots+row)*cols+job%cols),2048);
            noc_async_write_barrier();
        }
        cb_pop_front(2,1);
    }
    cb_push_back(3,1);
}
