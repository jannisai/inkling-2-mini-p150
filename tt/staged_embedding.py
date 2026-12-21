# SPDX-License-Identifier: MIT
"""A host BF16 embedding table for the long pooled text path.

Only the arguments of the embedding lookup use row numbers. Draft metadata,
suffix matching, corrections and the scheduler continue to receive token IDs.
The next upload is queued after all readers of the previous block.
"""
import torch


def selected(weight, ids, capacity):
    rows = torch.as_tensor(ids, device="cpu").reshape(-1).long()
    if not 0 < len(rows) <= capacity:
        raise ValueError(f"Expected 1..{capacity} embedding indices")
    if len(rows) < capacity:
        rows = torch.nn.functional.pad(rows, (0, capacity - len(rows)))
    return weight.index_select(0, rows)


class HostEmbedding:
    def __init__(self, device, weight, *, pooled, packed, images, chunk, buckets):
        if not (pooled and packed) or images or chunk not in (2048, 4096, 8192):
            raise ValueError("Host embedding requires a packed, pooled text server")
        if weight.ndim != 2 or weight.size(1) != 2304:
            raise ValueError("Unexpected embedding dimensions")
        import ttnn
        self.weight = weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        def allocate(rows):
            return ttnn.from_torch(selected(self.weight, [0], rows), dtype=ttnn.bfloat16,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        self.verify = allocate(32)
        self.draft = allocate(16)
        self.prompt = allocate(chunk)
        # A trace captures device addresses. Allocate all persistent inputs
        # before any of the prompt or verification traces can be recorded.
        self.positions = {}
        for count in sorted(set(buckets) | set(range(1, 17))):
            data = torch.arange(count, dtype=torch.int32).reshape(1, count)
            self.positions[count] = ttnn.from_torch(data, dtype=ttnn.uint32,
                                                    layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    def indices(self, count):
        return self.positions[count]

    def _upload(self, table, ids):
        import ttnn
        data = selected(self.weight, ids, table.shape[0])
        src = ttnn.from_torch(data, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(src, table)

    def verify_rows(self, ids):
        self._upload(self.verify, ids)
        return range(len(ids))

    def draft_rows(self, anchors):
        self._upload(self.draft, anchors)

    def prompt_rows(self, ids):
        self._upload(self.prompt, ids)
