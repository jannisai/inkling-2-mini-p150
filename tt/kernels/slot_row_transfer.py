"""Transfer active BF16 or FP32 decode rows into and out of dedicated warmed tile buffers: 2 to 16 rows (faces 0
and 1 of the packed tiles; 16 since decode60 round 19, where the grouped step of 16 requests concatenated)."""
from pathlib import Path

import torch
import ttnn

from .worker_grid import row_major_workers


MAX_ROWS = 16


def _standard_tiles(tensor):
    if tensor.layout != ttnn.TILE_LAYOUT or tensor.is_sharded():
        return False
    tile = tensor.spec.tile
    return tuple(tile.tile_shape) == (32,32) and not tile.transpose_of_faces and not tile.transpose_within_face


def _can_gather(rows):
    source = rows[0]
    shape = tuple(source.shape)
    return (2 <= len(rows) <= MAX_ROWS and len(shape) == 4 and shape[:3] == (1,1,1)
            and shape[3] % 32 == 0 and source.dtype in (ttnn.bfloat16, ttnn.float32)
            and all(tuple(r.shape) == shape and r.dtype == source.dtype and _standard_tiles(r)
                     and r.memory_config() == source.memory_config() for r in rows))


def projection_rows(device, count, width):
    """Transient BF16 input for a dense stream that only reads its active rows."""
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape((1, 1, count, width)), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.L1_MEMORY_CONFIG,
    )


def gather_projection(rows):
    """Keep the gathered panel until its projection. Never retain it alongside prefill scratch."""
    source = rows[0]
    if source.dtype != ttnn.bfloat16 or not _can_gather(rows):
        return None
    panel = projection_rows(source.device(), len(rows), source.shape[-1])
    _transfer(panel, rows, True)
    return panel


class SlotRowTransfers:
    def __init__(self, device):
        self.device = device
        self.buffers = {}
        self.sealed = False

    def _buffers(self, role, direction, n, width, dtype):
        key = (role, direction, n, width, dtype)
        outputs = self.buffers.get(key)
        if outputs is None and not self.sealed:
            # Explicitly zero every padded lane before capture. Subsequent programs
            # write only the live faces, and callers only read these role-owned buffers.
            count, height = (1, n) if direction == "gather" else (n, 1)
            zero = torch.zeros((1,1,height,width), dtype=torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32)
            outputs = [ttnn.from_torch(zero, dtype=dtype, layout=ttnn.TILE_LAYOUT, pad_value=0.0,
                                       device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG) for _ in range(count)]
            self.buffers[key] = outputs
        return outputs

    def gather(self, role, rows):
        source = rows[0]
        if _can_gather(rows):
            out = self._buffers(role, "gather", len(rows), source.shape[3], source.dtype)
            if out is not None:
                _transfer(out[0], rows, True)
                return out[0]
        return ttnn.concat(rows, dim=2)

    def rows(self, role, n, width, dtype):
        """The kept [1,1,n,width] buffer that gather(role, ...) of n rows fills, for a program that writes the rows
        itself; None where gather would concatenate (n outside 2..16) or the buffers are sealed without it."""
        if not 2 <= n <= MAX_ROWS or width % 32 or dtype not in (ttnn.bfloat16, ttnn.float32):
            return None
        outputs = self._buffers(role, "gather", n, width, dtype)
        return None if outputs is None else outputs[0]

    def scatter(self, role, matrix, n):
        shape = tuple(matrix.shape)
        if (2 <= n <= MAX_ROWS and len(shape) == 4 and shape[:3] == (1,1,n)
                and shape[3] % 32 == 0 and matrix.dtype in (ttnn.bfloat16, ttnn.float32)
                and _standard_tiles(matrix)):
            outputs = self._buffers(role, "scatter", n, shape[3], matrix.dtype)
            if outputs is not None:
                _transfer(matrix, outputs, False)
                return outputs
        return [matrix[:,:,i:i+1,:] for i in range(n)]


def _transfer(matrix, rows, gather):
    cols = matrix.shape[-1] // 32
    grid = matrix.device().compute_with_storage_grid_size()
    workers = min(cols, grid.x * grid.y)
    _, cores = row_major_workers(grid.x, workers, grouped=True)
    byte_width = 2 if matrix.dtype == ttnn.bfloat16 else 4
    args = [len(rows), byte_width, *ttnn.TensorAccessorArgs(matrix).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(rows[0]).get_compile_time_args()]
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(Path(__file__).with_suffix("") / "transfer.cpp"),
        core_ranges=cores, config=ttnn.ReaderConfigDescriptor(), compile_time_args=args,
        common_runtime_args=[cols, workers, grid.x, matrix.buffer_address(), *(r.buffer_address() for r in rows)],
        defines=[("GATHER_ROWS","1")] if gather else [])
    size = 1024 * byte_width
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=matrix.dtype, page_size=size)
    scratch = ttnn.CBDescriptor(total_size=size, core_ranges=cores, format_descriptors=[fmt])
    ttnn.generic_op([matrix, *rows], ttnn.ProgramDescriptor(kernels=[kernel], cbs=[scratch]))
