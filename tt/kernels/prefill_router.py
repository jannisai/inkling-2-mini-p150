"""Project 32-row router blocks, keeping two router weight tiles per K step in local memory."""

from pathlib import Path
import ttnn
from .worker_grid import prompt_kernels, row_major_workers


def logits(x, w):
    n, d = tuple(x.shape)[-2:]
    assert w.shape[-1] == 128 and n % 32 == 0 and d % 32 == 0
    device = x.device()
    out = ttnn.allocate_tensor_on_device(
        (1, 1, n, 128), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    grid = device.compute_with_storage_grid_size()
    bands = min(n // 32, grid.x * grid.y // 2)
    coords, cores = row_major_workers(grid.x, bands * 2)
    kt = d // 32
    readers = []
    computes = []
    writers = []
    for i, c in enumerate(coords):
        a = (i // 2) * (n // 32) // bands
        b = (i // 2 + 1) * (n // 32) // bands
        col = i % 2 * 2
        readers.append((c, [x.buffer_address(), w.buffer_address(), a, b, col]))
        computes.append((c, [b - a]))
        writers.append((c, [out.buffer_address(), a, b, col]))
    args = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi3, fp32_dest_acc_en=True, math_approx_mode=False
    )
    folder = Path(__file__).with_suffix("")

    def kd(file, cfg, ct, rt):
        return prompt_kernels(n, "router",
            kernel_source=str(folder / file),
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=rt,
            config=cfg,
        )

    kernels = [
        *kd("read.cpp", ttnn.ReaderConfigDescriptor(), [kt, *args(x), *args(w)], readers),
        *kd("compute.cpp", cfg, [kt], computes),
        *kd("write.cpp", ttnn.WriterConfigDescriptor(), args(out), writers),
    ]
    cbs = []
    for i, num, size, dt in (
        (0, 2 * kt, 2048 if x.dtype == ttnn.bfloat16 else 4096, x.dtype),
        (1, 2 * kt, 4096, ttnn.float32),
        (2, 4, 4096, ttnn.float32),
    ):
        fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=size)
        cbs.append(ttnn.CBDescriptor(total_size=num * size, core_ranges=cores, format_descriptors=[fmt]))
    ttnn.generic_op([x, w, out], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
    return out
