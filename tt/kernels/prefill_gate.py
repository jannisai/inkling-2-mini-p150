"""Single-pass pointwise gates for the independent FP32 prefill path."""

import ttnn
from .worker_grid import prompt_kernels, kernel_path, decode_rectangles, row_major_workers
from .headrows import NUM_CBS
from .rownorm import _vector_unpack_mode


def attn_output(heads, bundle, gate_offset, *, stripe=0, l1=False):
    num_heads, rows, width = heads.shape
    assert rows % 32 == width % 32 == 0 and gate_offset*32+num_heads*width <= bundle.shape[-1]
    return _run([heads, bundle], (1, 1, rows, num_heads*width), ttnn.bfloat16,
                [rows//32, num_heads, width//32, bundle.shape[-1]//32, gate_offset], stripe=stripe, l1=l1)


def message(forget, gate, hidden, previous):
    assert all(tuple(x.shape) == tuple(hidden.shape) for x in (forget, gate, previous))
    return _run([forget, gate, hidden, previous], tuple(hidden.shape), ttnn.float32, [])


def decode_attn_output(heads, bundle, gate_offset):
    """Flatten one SDPA output row per head and apply its projection gate."""
    _, _, count, width = heads.shape
    assert 0 < count <= 32 and width % 32 == 0
    return _run([heads, bundle], (1, 1, 1, count*width), ttnn.bfloat16,
                [width//32, gate_offset], decode=True)


def _run(inputs, shape, dtype, layout_args, decode=False, *, stripe=0, l1=False):
    device = inputs[0].device()
    assert all(x.layout == ttnn.TILE_LAYOUT for x in inputs)
    narrow = bool(stripe and inputs[1].dtype == ttnn.bfloat16)
    gate_dtype = ttnn.bfloat16 if narrow else ttnn.float32
    assert [x.dtype for x in inputs] == ([ttnn.bfloat16, gate_dtype] if decode or stripe else [ttnn.float32]*len(inputs))
    output = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT,
                                             device, ttnn.L1_MEMORY_CONFIG if l1 else ttnn.DRAM_MEMORY_CONFIG)
    tiles = ((shape[-2]+31)//32)*(shape[-1]//32)
    grid = device.compute_with_storage_grid_size()
    if stripe not in (0, 1, 2, 4) or (stripe and (decode or tiles % stripe)):
        raise ValueError("Use whole groups of 1, 2 or 4 attention tiles")
    units = tiles // (stripe or 1)
    ncores = min(units, grid.x*grid.y)
    coords, cores = row_major_workers(grid.x, ncores, grouped=decode and decode_rectangles())
    ranges = [(c, (i*units//ncores)*(stripe or 1), ((i+1)*units//ncores)*(stripe or 1))
              for i,c in enumerate(coords)]
    defines = [("MESSAGE_GATE", "1")] if len(inputs)==4 else []
    if stripe:
        defines.append(("HEAD_STRIPE", str(stripe)))
        if narrow:
            defines.append(("GATE_BF16", "1"))
    if decode:
        defines.append(("DECODE_RNE", "1"))
    def kernel(name, config, ct, rt):
        return prompt_kernels(shape[-2], "gate", kernel_source=kernel_path(__file__, name), core_ranges=cores, config=config,
                                     compile_time_args=ct, runtime_args=rt, defines=defines)
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en = True
    if stripe == 4:
        cfg.dst_full_sync_en = True
    cfg.math_approx_mode = False
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    modes = [ttnn.UnpackToDestMode.Default]*NUM_CBS
    if not narrow:
        modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)
    def accessor(x): return list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    ct = list(layout_args)
    for x in inputs: ct.extend(accessor(x))
    addresses = [x.buffer_address() for x in inputs]
    page = 4096 if dtype==ttnn.float32 else 2048
    kernels = [*kernel("read_decode.cpp" if decode else "read.cpp",ttnn.ReaderConfigDescriptor(),ct,[(c,addresses+[a,b]) for c,a,b in ranges]),
               *kernel("compute.cpp",cfg,[],[(c,[b-a]) for c,a,b in ranges]),
               *kernel("write.cpp",ttnn.WriterConfigDescriptor(),[page,*accessor(output)],
                      [(c,[output.buffer_address(),a,b]) for c,a,b in ranges])]
    buffers = []
    specs = ((0,ttnn.float32,4096,len(inputs)*2), (2,dtype,page,2))
    if stripe:
        specs = ((0,gate_dtype,2048 if narrow else 4096,2*stripe), (1,ttnn.bfloat16,2048,2*stripe), (2,dtype,page,2*stripe))
    for i, dt, size, pages in specs:
        fmt = ttnn.CBFormatDescriptor(buffer_index=i,data_format=dt,page_size=size)
        buffers.append(ttnn.CBDescriptor(core_ranges=cores,total_size=size*pages,format_descriptors=[fmt]))
    ttnn.generic_op([*inputs,output],ttnn.ProgramDescriptor(kernels=kernels,cbs=buffers))
    return output
