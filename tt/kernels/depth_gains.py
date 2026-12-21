"""Score immutable residual rows and normalize across block depth in one program."""
import os
import ttnn
from .worker_grid import prompt_kernels, kernel_path, row_major_workers, row_worker_count, share_workers, panel_fan
from .headrows import f32_bits, NUM_CBS
from .rownorm import _vector_unpack_mode

def probabilities(entries, query, nq, scale, ck, *, past=(), raw=False, unit=False, mix=None, norm_next=False):
    depth=len(entries) + len(past)
    assert not past or (len(entries)==1 and not raw)
    rows, width=tuple(entries[0].shape)[-2:]
    assert width%32==rows%32==0 and 1<nq+1<=17 and (1<depth<=32 or raw and depth==1)
    cols=width//32
    row_tiles=rows//32
    device=query.device()
    grid=device.compute_with_storage_grid_size()
    narrow = False
    # The pooled first prompt can include one extra 128-token tile group.
    # Its 132 row tiles fit the same live gain storage on the stock grid.
    tail = rows == 4224 and os.getenv("INKLING_DEPTH_TAIL") == "1"
    # At 8192 tokens an FP32 output occupies 168 tiles on the busiest worker.
    # Only a direct RMS consumer fits beside it. The message controller needs
    # its own 225-tile scratch area, so keep those outputs in DRAM.
    long_live = (rows == 8192 and norm_next and os.getenv("INKLING_DEPTH_LONG") == "1"
                 and os.getenv("INKLING_FOLDED_HISTORY", "0") == "0")
    local = (mix is not None and nq == 1 and unit and depth <= 5
             and (rows in (2048, 3072, 4096) or tail or long_live) and (grid.x, grid.y) == (11, 10)
             and os.getenv("INKLING_DEPTH_STRIPE","3") == "3"
             and os.getenv("INKLING_LIVE_MIX") == "1")
    long_live = local and long_live
    if mix is None:
        out=ttnn.allocate_tensor_on_device(ttnn.Shape((depth,rows,nq)),ttnn.float32,ttnn.TILE_LAYOUT,device,ttnn.DRAM_MEMORY_CONFIG)
    else:
        states, offset = mix
        narrow = bool(states) and states[0].dtype == ttnn.bfloat16
        history_type = ttnn.bfloat16 if narrow else ttnn.float32
        if narrow and (nq != 1 or depth > 5 or os.getenv("INKLING_DEPTH_FOLD") != "1"):
            raise ValueError("Narrow history requires the single-query folded mix")
        stripe = int(os.getenv("INKLING_DEPTH_STRIPE","3"))
        # At depth five, two-column stripes and a single output buffer
        # use 18 tiles in CB8 + CB10, down from 30 in the usual layout.
        if long_live and depth == 5:
            stripe = 2
        if (not unit or not past or raw or len(states) != depth - 1 or depth > 6 or nq > 4
                or offset < 0 or offset+nq > 32 or offset//16 != (offset+nq-1)//16
                or stripe not in ((2, 3) if long_live else (3, 6, 9, 12))
                or 2 * stripe * (depth-1+nq) + 6*depth + nq*depth > 122
                or any(tuple(t.shape) != (1,1,rows,2304) or t.dtype != history_type
                       or t.layout != ttnn.TILE_LAYOUT or t.memory_config()!=ttnn.DRAM_MEMORY_CONFIG for t in states)):
            raise ValueError("Expected a supported depth panel and tile stripe")
        if local:
            outputs = [ttnn.allocate_tensor_on_device(entries[0].shape, ttnn.float32, ttnn.TILE_LAYOUT,
                                                       device, ttnn.L1_MEMORY_CONFIG)]
        else:
            outputs = [ttnn.allocate_tensor_on_device(entries[0].spec, device) for _ in range(nq)]
    if unit:
        if not past or width != 2304 or depth > 12 or entries[0].dtype != ttnn.float32:
            raise ValueError("Unit projection needs FP32 residuals and 1..11 cached score panels")
        if mix is None:
            state = ttnn.allocate_tensor_on_device(entries[0].spec, device)
    count=row_worker_count(row_tiles,grid.x*grid.y)
    coords, cores = row_major_workers(grid.x, count)
    tasks=[(c,i*row_tiles//count,(i+1)*row_tiles//count) for i,c in enumerate(coords)]
    flags = [("PAST_SCORES","1")] if past else [("RAW_SCORES","1")] if raw else []
    if local:
        flags.append(("INPLACE_UNIT","1"))
    if unit:
        flags.append(("LIVE_UNIT", "1"))
        if os.getenv("INKLING_DEPTH_TRIPLES") == "1":
            flags.append(("RMS_TRIPLES", "1"))
            span = int(os.getenv("INKLING_DEPTH_READ", "0"))
            if span:
                if span not in (6, 9, 12, 18, 24, 36, 72):
                    raise ValueError("Unsupported column stripe")
                flags.append(("RMS_STRIPE", str(span)))
    if mix is not None:
        flags += [("DEPTH_MIX",str(nq)),("DEPTH_STRIPE",str(stripe))]
        if nq == 1 and depth <= 5 and os.getenv("INKLING_DEPTH_FOLD") == "1":
            flags.append(("DEPTH_FOLD","1"))
            if narrow:
                flags.append(("NARROW_HISTORY","1"))
    fan = panel_fan("INKLING_DEPTH_FAN", rows)
    args, semaphores = share_workers(device, coords, cores, fan)
    # Let the second data mover distribute weights while the first
    # reads states. The math thread needs weights only after RMS.
    issue = (bool(semaphores) and (rows in (2048, 3072, 4096, 8192) or tail)
             and (grid.x, grid.y) == (11, 10) and os.getenv("INKLING_PANEL_OVERLAP") == "1")
    if issue:
        flags.append(("WRITER_PANEL", "1"))
    if semaphores:
        flags.append(("SHARE_PANEL", str(fan)))
    link = "score" if rows == 4096 or tail or mix is None else None
    def kernel(file,cfg,ct,rt):
        return prompt_kernels(rows, link, kernel_source=kernel_path(__file__, file),core_ranges=cores,
                                    config=cfg,compile_time_args=ct,runtime_args=rt,defines=flags)
    def accessor(x):return list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    cfg=ttnn.ComputeConfigDescriptor()
    cfg.math_approx_mode=False
    cfg.math_fidelity=ck.math_fidelity
    cfg.fp32_dest_acc_en=True
    modes=[ttnn.UnpackToDestMode.Default]*NUM_CBS
    for i in (3,4,5,6):modes[i]=ttnn.UnpackToDestMode.UnpackToDestFp32
    if unit:
        modes[7] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if mix is not None:
        for i in (8,9,11):
            modes[i]=ttnn.UnpackToDestMode.UnpackToDestFp32
    if narrow:
        modes[8] = ttnn.UnpackToDestMode.Default
    cfg.unpack_to_dest_mode=_vector_unpack_mode(ttnn)(modes)
    sources=[x.buffer_address() for x in (*entries,*past)]
    unit_cfg = [f32_bits(1 / width), f32_bits(1e-6)] if unit else []
    if mix is not None:
        read_args = [x.buffer_address() for x in states]
        write_args = [(offset//16)*256 + offset%16, *[t.buffer_address() for t in outputs]]
    else:
        read_args = []
        write_args = [out.buffer_address()] + ([state.buffer_address()] if unit else [])
    kernels=[*kernel('read.cpp',ttnn.ReaderConfigDescriptor(),[depth,cols,*accessor(entries[0]),*accessor(query)],
                    [(c,[a,b,query.buffer_address(),*sources,*read_args,*params]) for (c,a,b),params in zip(tasks,args,strict=True)]),
             *kernel('compute.cpp',cfg,[depth,cols,f32_bits(scale),*unit_cfg],[(c,[b-a]) for c,a,b in tasks]),
             *kernel('write.cpp',ttnn.WriterConfigDescriptor(),[depth,row_tiles,*accessor(out if mix is None else outputs[0])]+
                    ([cols,2+len(write_args),*accessor(query)] if issue else []),
                    [(c,[a,b,*write_args]+([query.buffer_address(),*params] if issue else []))
                     for (c,a,b),params in zip(tasks,args,strict=True)])]
    buffers=[]
    for idx,size in ((0,cols if unit else 2*cols),(1,cols),(2,depth),(3,1),(4,depth),(5,depth)):
        fmt=ttnn.CBFormatDescriptor(buffer_index=idx,data_format=ttnn.float32,page_size=4096)
        fmts=[fmt]
        if idx == 0 and mix is not None:
            # The score matmul unpacks this row to Src. SFPU reads the
            # very same memory through a second descriptor, in FP32.
            fmts.append(ttnn.CBFormatDescriptor(buffer_index=11,data_format=ttnn.float32,page_size=4096))
            if local:
                # Each squared reduction reads the raw panel to completion.
                # The second pass overwrites a tile only after its final read.
                fmts.append(ttnn.CBFormatDescriptor(buffer_index=7,data_format=ttnn.float32,page_size=4096))
        buffers.append(ttnn.CBDescriptor(total_size=size*4096,core_ranges=cores,format_descriptors=fmts))
    if unit and not local:
        fmt=ttnn.CBFormatDescriptor(buffer_index=7,data_format=ttnn.float32,page_size=4096)
        buffers.append(ttnn.CBDescriptor(total_size=cols*4096,core_ranges=cores,format_descriptors=[fmt]))
    if past:
        fmt=ttnn.CBFormatDescriptor(buffer_index=6,data_format=ttnn.float32,page_size=4096)
        # The scores are consumed before the reader can advance past
        # the history stripe stream. A single score panel suffices at 8K.
        score_pages = (1 if long_live else 2)*(depth-1)
        buffers.append(ttnn.CBDescriptor(total_size=score_pages*4096,core_ranges=cores,format_descriptors=[fmt]))
    if mix is not None:
        copies = 1 if long_live and depth == 5 else 2
        for idx,pages in ((8,2*stripe*(depth-1)),(9,depth*nq),(10,copies*stripe*nq)):
            size = 2048 if narrow and idx == 8 else 4096
            dtype = ttnn.bfloat16 if size == 2048 else ttnn.float32
            fmt=ttnn.CBFormatDescriptor(buffer_index=idx,data_format=dtype,page_size=size)
            buffers.append(ttnn.CBDescriptor(total_size=size*pages,core_ranges=cores,format_descriptors=[fmt]))
        ttnn.generic_op([*entries,*past,query,*states,*outputs],
                        ttnn.ProgramDescriptor(kernels=kernels,cbs=buffers,semaphores=semaphores))
        return outputs
    ttnn.generic_op([*entries,*past,query,out,*([state] if unit else [])],ttnn.ProgramDescriptor(kernels=kernels,cbs=buffers,semaphores=semaphores))
    return (out,state) if unit else out
