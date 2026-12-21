"""Stream selected expert matrices from the existing interleaved BFP8 or BFP4 weights on a single P150."""
import os
from pathlib import Path

import ttnn
from .worker_grid import bank_workers, routed_worker_ranges


def writer_input():
    """INKLING_ROUTED_WRITER_INPUT=1: a worker's writer reads its activation rows while its reader fetches the expert
    labels and starts the weight bursts, and the weight buffer holds INKLING_ROUTED_WEIGHT_BURSTS bursts (default
    12) instead of 2, so the bursts keep coming until the activation is in. Without it the reader does all three one
    after the other. The products and their order are the same."""
    return os.environ.get("INKLING_ROUTED_WRITER_INPUT") == "1"


def one_noc():
    """INKLING_ROUTED_SPLIT=1, only together with the writer input above and only for dual programs: every worker
    streams its weights through NOC_0 and its writer reads the activation and writes the output through NOC_1, as
    the dense stream does with INKLING_DENSE_STREAM_SPLIT. Without it the bank groups alternate between the NoCs."""
    return writer_input() and os.environ.get("INKLING_ROUTED_SPLIT") == "1"


def project(x, weights, ids, *, shared, strip=2, block=6, workers=None, bank_burst=False, grouped_banks=False, nearby=False, live_capacity=None, dual=False, read_only=False, second_request=None):
    device=x.device()
    _,experts,k,n=weights.shape
    selected=ids.shape[-1] if live_capacity is None else live_capacity
    if live_capacity is not None and (ids.shape[-1]!=32 or selected>24 or grouped_banks):
        raise ValueError("A dynamic expert list is padded to 32 and carries at most 24 unique IDs")
    rows=x.shape[-2]
    if (x.dtype!=ttnn.bfloat16 or weights.dtype not in (ttnn.bfloat8_b,ttnn.bfloat4_b) or ids.dtype!=ttnn.uint16
            or not 1<=rows<=3 or x.shape[-1]!=k or x.shape[-3]!=(1 if shared else selected)
            or k%(32*block) or n%(32*strip) or not 1<=strip<=4):
        raise ValueError("Unsupported selected expert projection")
    paired = second_request is not None
    if paired:
        x_b, ids_b = second_request
        if (not bank_burst or not grouped_banks or rows != 1 or selected != 8 or live_capacity is not None
                or len(ids.shape) != 2 or ids.shape[0] != 1 or ids.layout != ttnn.ROW_MAJOR_LAYOUT
                or any(a.shape != b.shape or a.dtype != b.dtype or a.layout != b.layout
                       or a.memory_config() != b.memory_config() for a, b in ((x, x_b), (ids, ids_b)))):
            raise ValueError("Paired projection requires two compatible top-eight rows and bank-packed weights")
    banks=device.dram_grid_size().x
    if bank_burst and ((not grouped_banks and strip!=1) or n//32%(banks*strip)):
        raise ValueError("Burst layout needs one column per worker and complete bank groups")
    kt,nt=k//32,n//32
    jobs=selected*(nt//strip)
    grid=device.compute_with_storage_grid_size()
    count=min(grid.x*grid.y,jobs,workers or jobs)
    # Whether the writer can read the activation (see the flags below: one activation per worker, one request).
    feedable = (not paired and live_capacity is None
                and (shared or (grouped_banks and count == selected * banks)))
    alternate = dual and not (feedable and one_noc())
    if grouped_banks and count % banks:
        raise ValueError("Use a whole number of eight-bank worker groups")
    coords = (bank_workers(device, grid, count // banks, alternate) if grouped_banks and nearby else
              [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(count)])
    rectangles = rows == 1 and grouped_banks and os.getenv("INKLING_ROUTED_RECTANGLES") == "1"
    cores = routed_worker_ranges(coords, rectangles)
    out=ttnn.allocate_tensor_on_device(ttnn.Shape((1,selected,rows,n)),ttnn.bfloat16,ttnn.TILE_LAYOUT,
                                       device,ttnn.DRAM_MEMORY_CONFIG)
    if paired:
        out_b = ttnn.allocate_tensor_on_device(out.spec, device)
    source=Path(__file__).with_suffix("")
    def args(*ts):
        return [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    flags = []
    if shared:
        flags.append(("SHARED_INPUT", "1"))
    if bank_burst:
        flags.append(("BANK_BURST", str(banks)))
    if grouped_banks:
        flags.append(("GROUPED_BANKS", str(banks)))
    if paired or live_capacity is not None:
        flags.append(("LIVE_COUNT", "1"))
    if paired:
        flags.append(("PAIRED_REQUESTS", "1"))
        if not shared and os.getenv("INKLING_STREAM_PAIR_DOWN_REUSE") == "1":
            flags.append(("PAIR_DOWN_REUSE", "1"))
    elif grouped_banks and count == selected * banks:
        flags.append(("RESIDENT_SLOT", "1"))
    if read_only:
        flags.append(("READ_ONLY", "1"))
    # One activation per worker and one request: the only programs in which the writer can read it (read.cpp).
    feed = (writer_input() and not paired and live_capacity is None
            and any(name in ("SHARED_INPUT", "RESIDENT_SLOT") for name, _ in flags))
    assert feed == (writer_input() and feedable), "selected_mm: the writer-input conditions disagree"
    if feed:
        flags.append(("WRITER_INPUT", "1"))
    bursts = max(2, int(os.environ.get("INKLING_ROUTED_WEIGHT_BURSTS", "12"))) if feed else 2
    def kernel(file,config,ct,rt,subset=cores):
        return ttnn.KernelDescriptor(kernel_source=str(source/file),core_ranges=subset,config=config,
                                     compile_time_args=ct,runtime_args=rt,defines=flags)
    active=[(c,i,(jobs-1-i)//count+1) for i,c in enumerate(coords)]
    cfg=ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity=ttnn.MathFidelity.HiFi2
    cfg.math_approx_mode=False
    cfg.fp32_dest_acc_en=True
    run=[(c,[x.buffer_address(),weights.buffer_address(),ids.buffer_address(),i,count,length]) for c,i,length in active]
    read_constants=[kt,nt,strip,block,selected,rows,*args(x,weights,ids)]
    write_constants=[strip,nt,selected,*args(out)]
    write_args=[(c,[out.buffer_address(),i,count,length]) for c,i,length in active]
    if feed:
        write_constants.extend([kt,rows,*args(x)])
        for _, runtime in write_args:
            runtime.append(x.buffer_address())
    if paired:
        for _, runtime in run:
            runtime.extend([x_b.buffer_address(), ids_b.buffer_address()])
        for _, runtime in write_args:
            runtime.append(out_b.buffer_address())
    descriptors=[kernel("math.cpp",cfg,[kt,strip,block],[(c,[length]) for c,_,length in active])]
    for direction in range(2 if alternate else 1):
        chosen=[i for i in range(count) if not alternate or (i//banks)%2==direction]
        subset = routed_worker_ranges([coords[i] for i in chosen], rectangles)
        if dual:
            paths=(ttnn.NOC.NOC_0,ttnn.NOC.NOC_1)
            reader=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1,noc=paths[direction])
            writer=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,noc=paths[1-direction])
        else:
            reader,writer=ttnn.ReaderConfigDescriptor(),ttnn.WriterConfigDescriptor()
        descriptors.extend([kernel("read.cpp",reader,read_constants,[run[i] for i in chosen],subset),
                            kernel("write.cpp",writer,write_constants,[write_args[i] for i in chosen],subset)])
    buffers=[]
    extra=[] if live_capacity is None and not paired else [(4,1,ttnn.uint32,4096),(5,1,ttnn.uint32,4096)]
    weight_bytes = 576 if weights.dtype == ttnn.bfloat4_b else 1088
    for index,pages,dt,size in extra + [(0,kt,ttnn.bfloat16,2048),(1,bursts*block*strip,weights.dtype,weight_bytes),
                                 (2,2*strip,ttnn.bfloat16,2048),(3,1,ttnn.uint32,256)]:
        fmt=ttnn.CBFormatDescriptor(buffer_index=index,data_format=dt,page_size=size)
        buffers.append(ttnn.CBDescriptor(total_size=pages*size,core_ranges=cores,format_descriptors=[fmt]))
    operands = [x, weights, ids, out]
    if paired:
        operands.extend([x_b, ids_b, out_b])
    ttnn.generic_op(operands, ttnn.ProgramDescriptor(kernels=descriptors, cbs=buffers))
    return (out, out_b) if paired else out


def reorder_for_bursts(weight, banks, strip=1):
    """Map logical tile (expert, k, n) to a bank lane, with consecutive K tiles adjacent on that bank."""
    e,k,n=weight.shape
    kt,nt=k//32,n//32
    if k%32 or n%(32*banks*strip):
        raise ValueError("Expected complete K tiles and N bank groups")
    tile_order=weight.reshape(e,kt,32,nt//(banks*strip),strip,banks,32).permute(0,3,1,4,5,2,6)
    return tile_order.contiguous().reshape(e,kt,nt,32,32).transpose(2,3).reshape(1,e,k,n)
