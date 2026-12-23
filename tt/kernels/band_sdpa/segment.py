# SPDX-License-Identifier: MIT
"""Extra per-worker BF16 state for a bounded-depth reduction of paged full attention."""
from pathlib import Path
import hashlib
import ttnn

def add_segment(desc,qrows,steps,*,debug=False):
    if not steps:
        return
    if steps not in (8,16,32,64,128,256) or not 32<=qrows<=512 or qrows%32:
        raise ValueError("Unsupported attention segment")
    kernels=list(desc.kernels)
    core,=[k for k in kernels if Path(k.kernel_source).name=='compute.cpp']
    ct=list(core.compile_time_args)
    if len(ct)<=24 or int(ct[24])!=1:
        raise ValueError("Segmented attention requires the streaming SDPA program")
    cbs=list(desc.cbs)
    used={fmt.buffer_index for c in cbs for fmt in c.format_descriptors}
    free=[i for i in range(32)if i not in used]
    if len(free)<3:
        raise ValueError("Three intermediate buffers required")
    header=Path(core.kernel_source).with_name("stream.hpp")
    impl=header.read_bytes()
    if b'ink_restart = false' not in impl:
        raise RuntimeError("Segmented SDPA was not built into this image")
    rev=hashlib.sha256(impl).hexdigest()[:8]
    meta=[('INK_SEGMENT_K',str(steps)),('INK_SEGMENT_REV','0x'+rev+'u')]
    for tag,i,tiles in zip(('SUM','MAX','OUT'),free,(1,1,4)):
        size=qrows//32*tiles*2048
        fmt=ttnn.CBFormatDescriptor(buffer_index=i,data_format=ttnn.bfloat16,page_size=2048)
        cbs.append(ttnn.CBDescriptor(total_size=size,core_ranges=core.core_ranges,format_descriptors=[fmt]))
        meta.append(('INK_HISTORY_'+tag,str(i)))
    if debug:
        print('segments',steps,meta,'allocated',sum(c.total_size for c in cbs),'q rows',qrows,flush=True)
    core.defines=[*core.defines,*meta]
    desc.cbs=cbs
    desc.kernels=kernels
