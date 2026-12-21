// SPDX-License-Identifier: MIT
// Each tile row contains 32 tokens of one head, already contiguous inside the
// projection's native tile layout. Reuse the head's scale across token rows.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t rt=get_compile_time_arg_val(0), cols=get_compile_time_arg_val(1);
    constexpr uint32_t hd=get_compile_time_arg_val(2), nt=(hd+31)/32;
    constexpr auto xa=TensorAccessorArgs<3>();
#ifdef FLAT_BF16
    constexpr uint32_t tile_bytes = 2048;
#else
    constexpr uint32_t tile_bytes = 4096;
#endif
    constexpr uint32_t face_bytes = tile_bytes / 4;
    const auto x=TensorAccessor(xa,get_arg_val<uint32_t>(0),tile_bytes);
#ifdef FLAT_WEIGHT
    constexpr auto wa=TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    const auto w=TensorAccessor(wa,get_arg_val<uint32_t>(1),4096);
#endif
    const uint32_t first=get_arg_val<uint32_t>(2),end=get_arg_val<uint32_t>(3),offset=get_arg_val<uint32_t>(4);
    const uint32_t scratch=get_write_ptr(7);
    uint32_t oldhead=0xffffffffu;
    for(uint32_t job=first;job<end;++job) {
        const uint32_t h=job/rt,r=job%rt,base=(h*hd)/32;
        cb_reserve_back(0,nt);
#ifdef FLAT_WEIGHT
        cb_reserve_back(1,nt);
        if(h!=oldhead) {
            for(uint32_t t=0;t<nt;++t) noc_async_read(w.get_noc_addr(base+t),scratch+t*4096,4096);
            noc_async_read_barrier(); invalidate_l1_cache();
            const auto* src=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
            auto* wt=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(1));
            for(uint32_t t=0;t<nt;++t)
                for(uint32_t f=0;f<4;++f)
                    for(uint32_t i=0;i<16;++i)
                        for(uint32_t c=0;c<16;++c) {
                            const uint32_t face=hd==16?h%2:f%2;
                            wt[t*1024+f*256+i*16+c]=(hd==16 && f%2)?0:src[t*1024+face*256+c];
                        }
            oldhead=h;
        }
#endif
        const uint32_t ptr=get_write_ptr(0);
        if constexpr(hd==16) {
            for(uint32_t part=0;part<2;++part) {
                noc_async_read(x.get_noc_addr(r*cols+offset+base,(2*part+h%2)*face_bytes),ptr+2*part*face_bytes,face_bytes);
                for(uint32_t i=0;i<face_bytes;i+=64)
                    noc_async_read<64>(get_noc_addr(MEM_ZEROS_BASE),ptr+(2*part+1)*face_bytes+i,64);
            }
        } else {
            for(uint32_t t=0;t<nt;++t)
                noc_async_read(x.get_noc_addr(r*cols+offset+base+t),ptr+t*tile_bytes,tile_bytes);
        }
        noc_async_read_barrier(); cb_push_back(0,nt);
#ifdef FLAT_WEIGHT
        cb_push_back(1,nt);
#endif
    }
}
