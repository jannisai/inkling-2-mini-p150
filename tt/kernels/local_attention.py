"""Original tiled FP32 attention with per-position relative logits and a zero-value sink."""
from pathlib import Path
import os
import ttnn
from .worker_grid import row_major_workers
from models.demos.inkling.tt.kernels.headrows import NUM_CBS, f32_bits
from models.demos.inkling.tt.kernels.rownorm import _vector_unpack_mode


def attend(q, k, v, relative, sink, scale, window, relative_weights=None):
    # q=[H,S,128], k=[KV,128,S], v=[KV,S,128].
    heads,rows,dim=q.shape
    kv,_,_=k.shape
    extent=relative.shape[-1] if relative_weights is None else relative_weights.shape[-1]
    assert heads%kv==0 and heads%8==0 and dim==128 and 32<=rows<=2048 and rows%32==0
    expected=(rows,heads,extent) if relative_weights is None else (heads,rows,32)
    assert tuple(relative.shape)==expected and tuple(sink.shape)==(rows,heads)
    assert tuple(k.shape)==(kv,dim,rows) and tuple(v.shape)==(kv,rows,dim)
    assert extent%32==0 and all(x.dtype==ttnn.float32 for x in (q,k,v,relative,sink))
    device=q.device()
    rel=ttnn.to_layout(relative,ttnn.ROW_MAJOR_LAYOUT) if relative_weights is None else relative
    sinks=ttnn.to_layout(sink,ttnn.ROW_MAJOR_LAYOUT)
    out=ttnn.allocate_tensor_on_device(q.shape,ttnn.float32,ttnn.TILE_LAYOUT,device,ttnn.DRAM_MEMORY_CONFIG)
    # Repeated query tiles read the same V tiles during long prefill.
    if rows >= 512 and os.getenv("INKLING_PREFILL_VALUE_L1") == "1":
        v = ttnn.to_memory_config(v, ttnn.L1_MEMORY_CONFIG)
    inputs=[q,k,v,rel,sinks]
    grid=device.compute_with_storage_grid_size()
    shared_keys=(os.getenv("INKLING_SHARE_SLIDING_KEYS")=="1" and window==1024 and heads==3*kv
                 and relative_weights is not None and rows>=512)
    count=min(grid.x*grid.y,rows//32*(kv if shared_keys else heads))
    coords, cores = row_major_workers(grid.x, count)
    directory=Path(__file__).with_suffix('')
    key_block = int(os.getenv("INKLING_ATTN_KEY_BLOCK", "1"))
    if key_block not in (1,2,4):
        raise ValueError("Attention key blocks must contain 1, 2 or 4 tiles")
    if shared_keys:
        key_block=1
    parallel = os.getenv("INKLING_ATTN_PARALLEL_BIAS") == "1"
    def kernel(file,config,ct,rt,extra=()):
        defines = [("LOCAL_RELATIVE","1")] if relative_weights is not None else []
        if os.getenv("INKLING_PREFILL_BIAS_INTERIOR") == "1" and relative_weights is not None:
            defines.append(("BIAS_INTERIOR", "1"))
        if shared_keys: defines.append(("SHARE_KEYS","1"))
        if key_block>1:
            defines.append(("KEY_BLOCK",str(key_block)))
        if os.getenv("INKLING_ATTN_BIAS_ROWS") == "1":
            defines.append(("BIAS_ROWS","1"))
        if parallel:
            defines.append(("PARALLEL_BIAS","1"))
        return ttnn.KernelDescriptor(kernel_source=str(directory/file),core_ranges=cores,config=config,
                                     compile_time_args=ct,runtime_args=rt,defines=defines+list(extra))
    ct=[rows,heads,kv,extent,window]
    for x in inputs: ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    if relative_weights is not None:
        ct.extend(ttnn.TensorAccessorArgs(relative_weights).get_compile_time_args())
    cfg=ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en=True
    cfg.math_approx_mode=False
    cfg.math_fidelity=ttnn.MathFidelity.HiFi3
    modes=[ttnn.UnpackToDestMode.Default]*NUM_CBS
    for i in (2,3,4,5,6): modes[i]=ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode=_vector_unpack_mode(ttnn)(modes)
    addresses=[x.buffer_address() for x in inputs]
    reads = [(c,addresses+[i,count]+([] if relative_weights is None else [relative_weights.buffer_address()]))
             for i,c in enumerate(coords)]
    if parallel:
        writer = kernel("read.cpp",ttnn.WriterConfigDescriptor(),
                        [*ct,*ttnn.TensorAccessorArgs(out).get_compile_time_args()],
                        [(c,[*args,out.buffer_address()]) for c,args in reads], [("BIAS_WRITER","1")])
    else:
        writer = kernel("write.cpp",ttnn.WriterConfigDescriptor(),
                        [rows//32,heads,*ttnn.TensorAccessorArgs(out).get_compile_time_args()],
                        [(c,[out.buffer_address(),i,count]) for i,c in enumerate(coords)])
    programs=[kernel("read.cpp",ttnn.ReaderConfigDescriptor(),ct,reads),
              kernel("compute.cpp",cfg,[rows//32,heads,window,f32_bits(scale),extent//32],
                     [(c,[i,count]) for i,c in enumerate(coords)]), writer]
    buffers=[]
    capacity=(min(rows//32,window//32+1) if window else rows//32)+1
    # Give the bias writer a head start while the compute core forms QK.
    bias_pages = min(capacity, 16) if os.getenv("INKLING_PREFILL_BIAS_INTERIOR") == "1" and parallel and relative_weights is not None else 2
    cb_pages=[(0,4,4096),(1,(capacity-1)*4 if shared_keys else 8*key_block,4096),(2,bias_pages,4096),(3,1,4096),(4,capacity,4096),
                           (5,capacity,4096),(6,capacity,4096),(7,8,4096),(8,8,4096),
                           (10,32,((heads*4+63)//64)*64)]
    if relative_weights is None:
        cb_pages.append((9,32,extent*4))
    else:
        cb_pages.extend([(9,extent//32,4096),(11,1,4096),(12,extent//32,4096)])
    for idx,pages,page in cb_pages:
        fmt=ttnn.CBFormatDescriptor(buffer_index=idx,data_format=ttnn.float32,page_size=page)
        buffers.append(ttnn.CBDescriptor(total_size=pages*page,core_ranges=cores,format_descriptors=[fmt]))
    ttnn.generic_op([*inputs,out]+([] if relative_weights is None else [relative_weights]),ttnn.ProgramDescriptor(kernels=programs,cbs=buffers))
    return out
