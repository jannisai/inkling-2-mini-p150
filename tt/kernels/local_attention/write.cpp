// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t qt=get_compile_time_arg_val(0),heads=get_compile_time_arg_val(1);
    constexpr auto args=TensorAccessorArgs<2>();
    const auto out=TensorAccessor(args,get_arg_val<uint32_t>(0),4096);
    const uint32_t first=get_arg_val<uint32_t>(1),step=get_arg_val<uint32_t>(2);
#ifdef SHARE_KEYS
    for(uint32_t index=0;;++index) {
        const uint32_t job=(first+index/3*step)*3+index%3;
        if(job>=qt*heads) break;
#else
    for(uint32_t job=first;job<qt*heads;job+=step) {
#endif
        const uint32_t pos=((job%heads)*qt+job/heads)*4;
        cb_wait_front(8,4);
        for(uint32_t d=0;d<4;++d) noc_async_write(get_read_ptr(8)+d*4096,out.get_noc_addr(pos+d),4096);
        noc_async_write_barrier(); cb_pop_front(8,4);
    }
}
