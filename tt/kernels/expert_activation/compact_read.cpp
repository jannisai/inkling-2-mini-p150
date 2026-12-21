// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t cols=get_compile_time_arg_val(0), slots=get_compile_time_arg_val(1);
    constexpr auto args=TensorAccessorArgs<2>();
    const auto gu=TensorAccessor(args,get_arg_val<uint32_t>(0),2048);
    for (uint32_t job=get_arg_val<uint32_t>(1);job<get_arg_val<uint32_t>(2);++job) {
        const uint32_t first=(job/cols)*slots, col=job%cols;
        cb_reserve_back(0,2);
        const uint32_t a=get_write_ptr(0);
        for (uint32_t row=0;row<slots;++row)
            for (uint32_t half=0;half<2;++half)
                for (uint32_t part=0;part<2;++part) {
                    const uint32_t tile=((first+row)*2+part)*cols+col;
                    noc_async_read(gu.get_noc_addr(tile,half*512),a+2048*part+half*512+row*64,32);
                }
        noc_async_read_barrier();cb_push_back(0,2);
    }
}
