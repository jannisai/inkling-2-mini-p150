"""Device-resident rollback of one sequence's convolution history during target verification."""
import math
import os
from pathlib import Path

import ttnn

from .. import seqstate


class DecodeCheckpoint:
    def __init__(self, model):
        tensors = []
        head_states = []
        for conv in seqstate.convs(model):
            form = seqstate.live_form(conv)
            state = conv.head.state if form == "head" else conv.state
            if (state.dtype != ttnn.float32 or state.layout != ttnn.TILE_LAYOUT
                    or state.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
                raise ValueError("Decode checkpoint requires interleaved FP32 convolution history in DRAM")
            tensors.append(state)
            head_states.append(form == "head")
        self.tensors = tensors
        self.device = model.mesh_device
        tiles = [math.prod(t.padded_shape) // 1024 for t in tensors]
        self.tiles = sum(tiles)
        grid = self.device.compute_with_storage_grid_size()
        workers = min(self.tiles, grid.x * grid.y)
        coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(workers)]
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        self.compact = os.getenv("INKLING_MTP_HISTORY") == "1"
        if self.compact:
            self._compact_plan(coords, head_states)
            return
        self.jobs = []
        for i, core in enumerate(coords):
            lo, hi = i*self.tiles//workers, (i+1)*self.tiles//workers
            parts = []
            offset = 0
            for state, length in zip(tensors, tiles):
                first, end = max(offset, lo), min(offset+length, hi)
                if end > first:
                    parts.extend([state.buffer_address(), first-offset, first, end-first])
                offset += length
            self.jobs.append((core, parts))
        # One worker owns all three lags of a head tile. Chain histories store all lags in one tile.
        tasks = [length//3 if head else length for length,head in zip(tiles,head_states)]
        self.spans = []
        for i,core in enumerate(coords):
            lo,hi = i*sum(tasks)//workers,(i+1)*sum(tasks)//workers
            records = []
            job_offset = image_offset = 0
            for state,count,pages,head in zip(tensors,tasks,tiles,head_states):
                first,end=max(lo,job_offset),min(hi,job_offset+count)
                if first < end:
                    records.extend([state.buffer_address(), image_offset, count if head else 0,
                                    first-job_offset,end-job_offset])
                image_offset+=pages
                job_offset+=count
            self.spans.append((core,records))
        fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=4096)
        self.staging = ttnn.CBDescriptor(core_ranges=self.cores, total_size=4096, format_descriptors=[fmt])

    def _compact_plan(self, coords, heads):
        """One column belongs to a single worker. Balance by the live payload size."""
        from .worker_grid import row_major_workers
        groups = []
        for state, head in zip(self.tensors, heads):
            shape = tuple(state.shape)
            if (shape[:-1] != ((1, 3, 8) if head else (1, 1, 3)) or shape[-1] % 32):
                raise ValueError(f"Unexpected convolution shape for compact prefix rollback: {shape}")
            groups.append((state.buffer_address(), shape[-1] // 32, 8 if head else 1))
        total = sum(cols * units for _, cols, units in groups)
        count = min(len(coords), max(1, total // max(t[2] for t in groups)))
        grid = self.device.compute_with_storage_grid_size()
        coords, self.cores = row_major_workers(grid.x, count)
        # Partition by complete columns. One data-movement processor owns
        # all the lags of a given column during both save and commit.
        self.sides = 2 if os.getenv("INKLING_MTP_HISTORY_DUAL") == "1" and total >= 2*count*8 else 1
        count *= self.sides
        coords = list(coords) * self.sides
        plans = [[] for _ in coords]
        sizes = [0] * count
        offset = 0
        for addr, cols, units in groups:
            for col in range(cols):
                w = (offset + units//2) * count // total
                parts = plans[w]
                if col == 0 or not parts or parts[-4] != addr:
                    parts.extend([addr, col, col+1, cols if units == 8 else 0])
                else:
                    parts[-2] = col+1
                sizes[w] += 384 * units
                offset += units
        words = max(map(len, plans))
        pages = (max(sizes)+4095)//4096
        if min(sizes) == 0 or words + 6 > 240 or pages > 128:
            raise ValueError("Unsupported compact history geometry")
        self.compact_pages = pages
        self.tiles = pages * count
        self.packed_jobs = [(c, i*pages, [len(parts)//4, *parts, *([0]*(words-len(parts)))])
                            for i, (c, parts) in enumerate(zip(coords, plans))]
        self.scratch = []
        for side in range(self.sides):
            fmt = ttnn.CBFormatDescriptor(buffer_index=side, data_format=ttnn.float32, page_size=4096)
            self.scratch.append(ttnn.CBDescriptor(core_ranges=self.cores, total_size=2*pages*4096,
                                                  format_descriptors=[fmt]))

    def _compact_copy(self, image, save, keep=0, shift=0):
        args = [(core, [image.buffer_address(), page, int(not save), keep, shift, *parts])
                for core, page, parts in self.packed_jobs]
        spec = list(ttnn.TensorAccessorArgs(image).get_compile_time_args())
        per_side = len(args) // self.sides
        kernels = []
        for side in range(self.sides):
            cfg = ttnn.WriterConfigDescriptor() if side else ttnn.ReaderConfigDescriptor()
            kernels.append(ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix("") / "compact.cpp"),
                core_ranges=self.cores, config=cfg, runtime_args=args[side*per_side:(side+1)*per_side],
                compile_time_args=[self.compact_pages, *spec, len(args[0][1])],
                defines=[("HISTORY_SIDE",str(side))]))
        ttnn.generic_op([*self.tensors, image], ttnn.ProgramDescriptor(kernels=kernels, cbs=self.scratch))

    def allocate(self):
        return ttnn.allocate_tensor_on_device(ttnn.Shape((self.tiles, 1, 32, 32)), ttnn.float32,
                                               ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG)

    def save(self, buffer):
        self._copy(buffer, False)

    def restore(self, buffer):
        self._copy(buffer, True)

    def commit_prefix(self, before, evaluated, keep):
        """Keep the first 0..evaluated input tokens of a verified block.

        Wide verification retains the displaced input rows in tile padding until the
        commit. Live lags are in reverse chronological order. Rows before
        the block come from the checkpoint. Future KV slots remain masked in decode.
        """
        from .offer_width import history_width
        limit = history_width() if self.compact else 3
        if not 0 <= keep <= evaluated <= limit:
            raise ValueError(f"Prefix commit requires 0 <= keep <= evaluated <= {limit}")
        if keep == evaluated:
            return
        if not keep:
            return self.restore(before)
        if self.compact:
            return self._compact_copy(before, False, min(3,keep), evaluated-keep)
        args = [(core,[before.buffer_address(),evaluated,keep,len(parts)//5,*parts]) for core,parts in self.spans]
        kernel = ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix("") / "prefix.cpp"),
            core_ranges=self.cores, config=ttnn.ReaderConfigDescriptor(), runtime_args=args,
            compile_time_args=list(ttnn.TensorAccessorArgs(before).get_compile_time_args()))
        ttnn.generic_op([*self.tensors,before],ttnn.ProgramDescriptor(kernels=[kernel],cbs=[self.staging]))

    def _copy(self, buffer, restore):
        if self.compact:
            return self._compact_copy(buffer, not restore)
        arguments = [(core, [buffer.buffer_address(), len(parts)//4, *parts]) for core, parts in self.jobs]
        spec = list(ttnn.TensorAccessorArgs(buffer).get_compile_time_args())
        kernel = ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix("") / "copy.cpp"),
            core_ranges=self.cores, config=ttnn.ReaderConfigDescriptor(), runtime_args=arguments,
            compile_time_args=spec, defines=[("RESTORE", "1")] if restore else [])
        ttnn.generic_op([*self.tensors, buffer], ttnn.ProgramDescriptor(kernels=[kernel], cbs=[self.staging]))
