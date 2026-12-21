// SPDX-License-Identifier: MIT
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t rows=get_compile_time_arg_val(0), chunks=get_compile_time_arg_val(1);
    constexpr uint32_t block=get_compile_time_arg_val(2), blocks=get_compile_time_arg_val(3);
    constexpr uint32_t wave=get_compile_time_arg_val(4), tokens=rows*chunks;
    constexpr uint32_t report=get_compile_time_arg_val(5);
    constexpr auto ip=TensorAccessorArgs<6>();
    constexpr auto wp=TensorAccessorArgs<ip.next_compile_time_args_offset()>();
    constexpr auto hp=TensorAccessorArgs<wp.next_compile_time_args_offset()>();
    constexpr auto dp=TensorAccessorArgs<hp.next_compile_time_args_offset()>();
    constexpr auto lp=TensorAccessorArgs<dp.next_compile_time_args_offset()>();
    constexpr auto sp=TensorAccessorArgs<lp.next_compile_time_args_offset()>();
    const auto ids=TensorAccessor(ip,get_arg_val<uint32_t>(0),256);
    const auto weights=TensorAccessor(wp,get_arg_val<uint32_t>(1),256);
    const auto hist=TensorAccessor(hp,get_arg_val<uint32_t>(2),512);
    const auto dest=TensorAccessor(dp,get_arg_val<uint32_t>(3),256);
    const auto labels=TensorAccessor(lp,get_arg_val<uint32_t>(4),wave*2);
    const auto scales=TensorAccessor(sp,get_arg_val<uint32_t>(5),tokens*4);
    const uint32_t task=get_arg_val<uint32_t>(7);
    const uint32_t in=get_write_ptr(0), wt=get_write_ptr(1), ht=get_write_ptr(2);
    const uint32_t lbl=get_write_ptr(3), out=get_write_ptr(4);
    for(uint32_t j=0;j<rows/8;++j) {
        noc_async_read(ids.get_noc_addr(task*rows/8+j),in+256*j,256);
        noc_async_read(weights.get_noc_addr(task*rows/8+j),wt+256*j,256);
    }
    for(uint32_t c=0;c<chunks;++c) noc_async_read(hist.get_noc_addr(c),ht+c*512,512);
    noc_async_read_barrier(); invalidate_l1_cache();
    const auto* histograms=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ht);
    auto* entries=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(in);
    const auto* gains=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wt);
    auto* group=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(lbl);
    auto* coeff=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out);
    uint32_t cursor[128], groups=0;
    for(uint32_t e=0;e<128;++e) {
        uint32_t before=0,total=0;
        for(uint32_t c=0;c<chunks;++c) {
            const uint32_t v=histograms[c*128+e]; total+=v;
            if(c<task) before+=v;
        }
        cursor[e]=groups*block+before;
        const uint32_t next=groups+(total+block-1)/block;
        if(task==0) for(uint32_t j=groups;j<next;++j) group[j]=e;
        groups=next;
    }
    if(task==0) {
        if constexpr(report) {
            constexpr auto cp=TensorAccessorArgs<sp.next_compile_time_args_offset()>();
            const auto count=TensorAccessor(cp,get_arg_val<uint32_t>(6),32);
            coeff[0]=groups;
            for(uint32_t i=1;i<8;++i) coeff[i]=0;
            noc_async_write(out,count.get_noc_addr(0),32);
            noc_async_write_barrier();
        }
        for(uint32_t j=groups;j<blocks;++j) group[j]=0;
        for(uint32_t j=0;j<blocks/wave;++j) noc_async_write(lbl+j*wave*2,labels.get_noc_addr(j),wave*2);
    }
    for(uint32_t r=0;r<rows;++r) {
        uint32_t sorted[8];
        for(uint32_t i=0;i<8;++i) {
            const uint32_t key=entries[r*8+i]*8+i;
            uint32_t pos=i;
            while(pos && sorted[pos-1]>key) { sorted[pos]=sorted[pos-1]; --pos; }
            sorted[pos]=key;
        }
        for(uint32_t j=0;j<8;++j) {
            const uint32_t key=sorted[j];
            entries[r*8+j]=cursor[key/8]++;
            coeff[j*rows+r]=gains[r*8+key%8]&0xffffc000u;
        }
    }
    for(uint32_t j=0;j<rows/8;++j) noc_async_write(in+256*j,dest.get_noc_addr(task*rows/8+j),256);
    for(uint32_t j=0;j<8;++j) noc_async_write(out+j*rows*4,scales.get_noc_addr(j,task*rows*4),rows*4);
    noc_async_write_barrier();
}
