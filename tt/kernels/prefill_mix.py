"""Combine normalized states in their original accumulation order on the SFPU."""
import os
import ttnn
from .worker_grid import prompt_kernels, kernel_path, row_major_workers
from .headrows import NUM_CBS
from .rownorm import _vector_unpack_mode


def weighted_rows(states, gains, *, offset=0, compact_message=False):
    depth, rows, queries = gains.shape
    if offset<0 or offset+queries>32 or offset//16 != (offset+queries-1)//16:
        raise ValueError("Mix coefficients must fit a single tile face")
    width = states[0].shape[-1]
    if len(states) != depth or not 1 <= queries <= 16 or rows % 32 or width % 32:
        raise ValueError("Incompatible prefill states and probabilities")
    device = gains.device()
    if compact_message and (queries != 4 or width != 2304 or gains.dtype != ttnn.float32):
        raise ValueError("Expected four 2304-wide loop messages and FP32 gains")
    # Only the outgoing messages are rounded. The depth scores, immutable
    # states and the weighted sum in Dest remain FP32.
    storage = ttnn.bfloat16 if compact_message else ttnn.float32
    outputs = [ttnn.allocate_tensor_on_device(states[0].shape, storage, ttnn.TILE_LAYOUT,
                                               device, ttnn.DRAM_MEMORY_CONFIG) for _ in range(queries)]
    cols = width // 32
    tasks = rows // 32 * cols
    grid = device.compute_with_storage_grid_size()
    count = min(tasks, grid.x * grid.y)
    coords, cores = row_major_workers(grid.x, count)
    runs = [(c, i*tasks//count, (i+1)*tasks//count) for i, c in enumerate(coords)]
    inputs = [x.buffer_address() for x in states] + [(offset//16)*256 + offset%16]
    result = [x.buffer_address() for x in outputs]
    resident = os.getenv("INKLING_RESIDENT_MIX") == "1" and depth*(queries+3) <= 170
    plan = os.getenv("INKLING_SHARED_MIX")
    small = rows >= 1024 and ((queries == 3 and depth <= 5) or (queries == 4 and depth <= 4))
    group = resident and queries <= 4 and (plan == "1" or (plan == "selected" and small))
    fold = os.getenv("INKLING_PANEL_FOLD", "0") if group and queries in (3,4) else "0"
    if fold not in ("0", "1", "2"):
        raise ValueError("Expected INKLING_PANEL_FOLD=0, 1 or 2")
    link = "mix" if depth <= 3 and queries >= 3 else None
    def kernel(file, config, constants, arguments):
        return prompt_kernels(rows, link, kernel_source=kernel_path(__file__, file), core_ranges=cores,
                config=config, compile_time_args=constants, runtime_args=arguments,
                defines=[("INK_COL_MIX",str(int(os.getenv("INKLING_COL_MIX") == "1"))),
                         ("INK_QUERY_PANEL",str(int(group))),
                         ("INK_PANEL_FOLD",fold)])

    config = ttnn.ComputeConfigDescriptor()
    config.fp32_dest_acc_en = True
    config.math_approx_mode = False
    config.math_fidelity = ttnn.MathFidelity.HiFi4
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
    modes[:2] = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 2
    config.unpack_to_dest_mode = _vector_unpack_mode(ttnn)(modes)
    accessor = list(ttnn.TensorAccessorArgs(gains).get_compile_time_args())
    if group:
        config.dst_full_sync_en = True
    compute = (kernel("panel.cpp" if group else "resident_compute.cpp", config, [depth,queries,cols], [(c,[a,b]) for c,a,b in runs])
               if resident else kernel("compute.cpp", config, [depth], [(c,[(b-a)*queries]) for c,a,b in runs]))
    programs = [
        *kernel("resident_read.cpp" if resident else "reader.cpp", ttnn.ReaderConfigDescriptor(), [depth, queries, rows//32, cols] + accessor,
               [(c, [gains.buffer_address(), first, end] + inputs) for c, first, end in runs]),
        *compute,
        *kernel("writer.cpp", ttnn.WriterConfigDescriptor(), [queries] + accessor,
               [(c, [first, end] + result) for c, first, end in runs]),
    ]
    buffers = []
    for idx, pages in ((0, 2*depth if resident else 2), (1, depth if group else queries*depth if resident else 2), (2, 2*queries if group else 2), (3, depth)):
        dtype = storage if idx == 2 else ttnn.float32
        size = 2048 if dtype == ttnn.bfloat16 else 4096
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=size)
        buffers.append(ttnn.CBDescriptor(total_size=size*pages, core_ranges=cores, format_descriptors=[fmt]))
    ttnn.generic_op([gains, *states, *outputs], ttnn.ProgramDescriptor(kernels=programs, cbs=buffers))
    return outputs
