// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main(){
    constexpr uint32_t strip=get_compile_time_arg_val(0),cols=get_compile_time_arg_val(1),qt=get_compile_time_arg_val(2);
    constexpr uint32_t heads=get_compile_time_arg_val(3),window=get_compile_time_arg_val(4);
    constexpr auto oa=TensorAccessorArgs<5>();constexpr auto sa=TensorAccessorArgs<oa.next_compile_time_args_offset()>();
    const auto out=TensorAccessor(oa,get_arg_val<uint32_t>(0),2048);const auto s=TensorAccessor(sa,get_arg_val<uint32_t>(1),4096);
    const uint32_t first=get_arg_val<uint32_t>(4),sp=get_write_ptr(3);
    const auto* sink=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sp);
    for(uint32_t job=get_arg_val<uint32_t>(2);job<get_arg_val<uint32_t>(3);++job){
#if INK_LIFT_TRIANGLE
        const uint32_t skip=get_arg_val<uint32_t>(5),live=get_arg_val<uint32_t>(6);
        const uint32_t g=job+(job/live+1)*skip;
#else
        const uint32_t g=job;
#endif
        constexpr uint32_t per=32/INK_FOLD;
        if(first==0){
            for(uint32_t f=0;f<INK_FOLD;++f){
                const uint32_t row=g*INK_FOLD+f,h=get_arg_val<uint32_t>(5+2*INK_LIFT_TRIANGLE)+row/qt;
                const uint32_t id=(row%qt+get_arg_val<uint32_t>(7+2*INK_LIFT_TRIANGLE))*((heads+31)/32)+h/32;
#if INK_LIFT_LANE
                // This worker uses one channel, in only its share of the rows.
                constexpr uint32_t block = per < 16 ? per : 16;
                const uint32_t start = get_arg_val<uint32_t>(6+2*INK_LIFT_TRIANGLE)*per;
                for (uint32_t r=start;r<start+per;r+=block) {
                    const uint32_t off=4*((r/16)*512 + (r%16)*16 + ((h/16)%2)*256);
                    noc_async_read(s.get_noc_addr(id,off),sp+f*4096+off,block*64);
                }
#else
                noc_async_read(s.get_noc_addr(id),sp+f*4096,4096);
#endif
            }
            noc_async_read_barrier();
        }
        const auto phase=get_arg_val<uint32_t>(6+2*INK_LIFT_TRIANGLE);
        cb_wait_front(2,strip); invalidate_l1_cache();
        const uint32_t base=get_read_ptr(2);
        for(uint32_t j=0;j<strip;++j){
            const uint32_t col=first+j,addr=base+j*2048;
            auto* v=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr);
            if(col==0 || (!INK_LIFT_BIAS && col>=cols-2)){
                auto* p=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
                const uint32_t fill=col==cols-2 && !window ? 0u:0xff80ff80u;
                if constexpr(!INK_LIFT_BIAS)for(uint32_t k=0;k<512;++k)p[k]=fill;
                if(col==0)for(uint32_t r=0;r<32;++r){
                    const uint32_t row=r/16*512+r%16*16;
                    const uint32_t f=r/per, rr=phase*per+r%per, h=get_arg_val<uint32_t>(5+2*INK_LIFT_TRIANGLE)+(g*INK_FOLD+f)/qt;
                    const uint32_t u=sink[f*1024+rr/16*512+rr%16*16+((h%32)/16)*256+h%16];
                    v[row]=uint16_t((u+0x7fffu+((u>>16)&1u))>>16);
                }
            }else if(!INK_LIFT_BIAS && (col==1 || (window && (col-1)*32+31>=window))){
                for(int r=0;r<32;++r)for(int c=0;c<32;++c){
                    const int d=(int(col)-1)*32+int(phase*per+r%per)-c;
                    if(d<0 || (window && uint32_t(d)>=window))
                        v[(r/16)*512+(c/16)*256+(r%16)*16+c%16]=0xff80;
                }
            }
            if constexpr(INK_FOLD==1){
                noc_async_write(addr,out.get_noc_addr(g*cols+col),2048);
            }else{
                for(uint32_t f=0;f<INK_FOLD;++f){
                    const uint32_t inrow=f*per,outrow=phase*per;
                    const uint32_t inoff=2*(inrow/16*512+inrow%16*16);
                    const uint32_t outoff=2*(outrow/16*512+outrow%16*16);
                    const uint32_t id=(g*INK_FOLD+f)*cols+col;
                    if constexpr(INK_FOLD==2){
                        noc_async_write(addr+inoff,out.get_noc_addr(id,outoff),1024);
                    }else{
                        for(uint32_t face=0;face<2;++face)
                            noc_async_write(addr+inoff+face*512,out.get_noc_addr(id,outoff+face*512),per*32);
                    }
                }
            }
        }
        noc_async_write_barrier();cb_pop_front(2,strip);
    }
}
