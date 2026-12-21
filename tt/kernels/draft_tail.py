# SPDX-License-Identifier: MIT
"""Refresh the prompt-specific columns in private proposal buffers between requests."""
from pathlib import Path

import torch
import ttnn

from .worker_grid import decode_workers


def write_columns(source, dest):
    if (source.dtype != dest.dtype or source.layout != dest.layout
            or source.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or dest.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
        raise ValueError("Expected equally formatted DRAM buffers")
    if source.layout == ttnn.TILE_LAYOUT:
        if (tuple(source.shape)[:-1] != tuple(dest.shape)[:-1] or len(dest.shape) != 4
                or tuple(dest.shape)[:2] != (1,1) or source.shape[-1] % 32 or dest.shape[-1] % 32):
            raise ValueError("Expected a full-height column block")
        cols, pitch = source.shape[-1]//32, dest.shape[-1]//32
        pages = ((source.shape[-2]+31)//32)*cols
        size = {ttnn.float32:4096, ttnn.bfloat16:2048, ttnn.bfloat8_b:1088}[source.dtype]
    else:
        if source.dtype != ttnn.uint32 or tuple(source.shape)[1:] != (16,) or tuple(dest.shape)[1:] != (16,):
            raise ValueError("Expected a token ID table")
        size, pages, cols, pitch = 64, source.shape[0], source.shape[0], dest.shape[0]
    if not 0 < cols < pitch:
        raise ValueError("Invalid draft tail length")
    grid = dest.device().compute_with_storage_grid_size()
    n = min(grid.x * grid.y, 32, pages)
    coords, cores = decode_workers(grid.x, n)
    tensors = [source, dest]
    args = [t.buffer_address() for t in tensors]
    rt = [(c,[*args, pages*i//n, pages*(i+1)//n]) for i,c in enumerate(coords)]
    access = [x for t in tensors for x in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    kernel = ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix("") / "put.cpp"),
        core_ranges=cores, config=ttnn.ReaderConfigDescriptor(), runtime_args=rt,
        compile_time_args=[size, cols, pitch, *access])
    fmt = ttnn.CBFormatDescriptor(buffer_index=0,data_format=ttnn.bfloat16,page_size=2048)
    cb = ttnn.CBDescriptor(total_size=16*4096, core_ranges=cores, format_descriptors=[fmt])
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=[]))


class PromptTail:
    """Each engine starts from the same static ranking, even on a trace hit."""
    def __init__(self, fixed, fallback, head, projection, bias):
        self.fixed, self.fallback = set(fixed), tuple(fallback)
        self.head, self.projection, self.bias = head, projection, bias
        self.prompt = []
        self.live = self.fallback
        self.dirty = False

    def append(self, tokens, count, start):
        if not start:
            self.prompt.clear()
        if len(self.prompt) != start:
            raise ValueError("Non-contiguous draft prompt")
        if tokens is None:
            # A synthetic startup prefill has no user tokens.
            self.prompt.extend([-1]*count)
        else:
            ids = tokens if isinstance(tokens, torch.Tensor) else ttnn.to_torch(tokens)
            self.prompt.extend(ids.reshape(-1)[:count].tolist())
        self.dirty = True

    def update(self, draft):
        from ..draft_rank import choose_tail
        if not self.dirty:
            return
        tail = choose_tail(self.fixed, self.fallback, self.prompt, self.head.shape[0])
        if tail != self.live:
            ids = torch.tensor(tail)
            w = self.head.index_select(0, ids).float()
            folded = (w @ self.projection).bfloat16()
            offset = (w @ self.bias).bfloat16()
            # Upload in exactly the formats and orientation used in Draft.__init__.
            for source, dest in ((w.T[None,None], draft.proposal_head),
                                 (folded.T[None,None], draft.corr_w),
                                 (offset.reshape(1,1,1,-1), draft.corr_bias)):
                write_columns(draft._upload(source, dest.dtype), dest)
            table = ttnn.from_torch(ids.int().reshape(-1,16), device=draft.device,
                                    dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            write_columns(table, draft.token_map)
            self.live = tail
        self.dirty = False
