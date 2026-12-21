"""Two position-zero prefill traces with refreshable token, page and valid-row inputs."""
from dataclasses import dataclass

import torch
import ttnn
from models.tt_transformers.tt.common import copy_host_to_device

from . import seqstate
from .multi_stream import fork_slot
from .prefill_tail import PrefillTail


def host_tensor(values, dtype=ttnn.int32):
    return ttnn.from_torch(values.to(torch.int32).contiguous(), dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT)


@dataclass
class Bucket:
    inputs: list
    tail: PrefillTail
    trace_id: object = None
    output: object = None


class TracedPrefill:
    def __init__(self, model, shared_slots):
        self.model = fork_slot(model) if shared_slots else model
        self.device = model.mesh_device
        self.buckets = {}
        self.ready = False

    def inputs(self, tokens, pages, n):
        rows = tokens.numel()
        block = self.model.block_size
        if not 0 < n <= rows or pages.numel() != (rows + block - 1) // block:
            raise ValueError('Invalid token or page count for prefill bucket')
        # Complete the last live physical page before decode reads it. The separate
        # endpoint for the convolution histories and LM head stays at the real token.
        work = min(rows, ((n + block - 1) // block) * block)
        def meta(count):
            return host_tensor(torch.tensor([[0, count, 0, 0, 0, 0, 0, 0]]), ttnn.uint32)
        return [host_tensor(tokens.reshape(1, -1)), host_tensor(pages.reshape(1, -1)), meta(n), meta(work)]

    def _body(self, bucket):
        tokens, pages = bucket.inputs[:2]
        model = self.model
        h = model._body(model._embed(tokens), None, pages, tokens.shape[-1], n_real=bucket.tail)
        return model._head(bucket.tail.collect(h, 1))

    def compile(self, lengths):
        if self.buckets:
            return
        prepared = {}
        for rows in lengths:
            tokens = torch.zeros(rows, dtype=torch.int32)
            pages = torch.arange((rows + self.model.block_size - 1) // self.model.block_size)
            uploads = self.inputs(tokens, pages, rows)
            inputs = copy_host_to_device(uploads, mesh_device=self.device)
            bucket = Bucket(inputs, PrefillTail(inputs[2], rows, inputs[3]))
            prepared[rows] = bucket
            self._body(bucket)
        ttnn.synchronize_device(self.device)
        self.buckets = prepared

    def capture(self):
        if self.ready:
            return
        if not self.buckets:
            raise RuntimeError("Compile prefill buckets before capture")
        try:
            for bucket in self.buckets.values():
                bucket.trace_id = ttnn.begin_trace_capture(self.device, cq_id=0)
                try:
                    bucket.output = self._body(bucket)
                finally:
                    ttnn.end_trace_capture(self.device, bucket.trace_id, cq_id=0)
            self.ready = True
            print(f"[inkling] captured prefill traces for {sorted(self.buckets)} rows", flush=True)
        except BaseException:
            self.close()
            raise

    def run(self, tokens, pages, n, target):
        bucket = self.buckets[tokens.numel()]
        if not self.ready:
            raise RuntimeError('Prefill traces must be captured during startup')
        copy_host_to_device(self.inputs(tokens, pages, n), bucket.inputs)
        ttnn.execute_trace(self.device, bucket.trace_id, cq_id=0, blocking=False)
        if self.model is not target:
            # Prefill writes into a private set of histories. Copy to the requested
            # physical slot without touching another request or its captured addresses.
            for src, dst in zip(seqstate.convs(self.model), seqstate.convs(target), strict=True):
                ttnn.assign(src.state, dst.state)
                if getattr(src, 'head', None) is not None:
                    ttnn.assign(src.head.state, dst.head.state)
        return bucket.output

    def close(self):
        self.ready = False
        for bucket in reversed(list(self.buckets.values())):
            if bucket.trace_id is not None:
                ttnn.release_trace(self.device, bucket.trace_id)
                bucket.trace_id = None
        self.buckets.clear()
