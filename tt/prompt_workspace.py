# SPDX-License-Identifier: MIT
"""Shared output storage for a pooled prompt replay.

The pooled runner consumes one chunk on CQ0, including the draft inputs
and the host copy of the final scores, before submitting the next chunk.
A private prompt lane can return several chunks together and must never
use this layout. No cache tensor belongs to this scratch allocation.
"""

import ttnn


def result_rows(device, widths, hidden, vocabulary, dtype, prefix_view):
    widths = sorted(set(widths))
    if (not widths or widths[0] <= 0 or widths[-1] > 2048 or any(n % 64 for n in widths)
            or hidden != 2304 or vocabulary <= 0 or dtype not in (ttnn.float32, ttnn.bfloat16)):
        raise ValueError("Expected complete short Inkling prompt tiles")

    def alloc(shape, fmt):
        return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), fmt,
                                              ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)

    logits = alloc((1, 1, 1, vocabulary), ttnn.float32)
    owners = [alloc((widths[-1] // 32, 1, 32, hidden), dtype) for _ in range(4)]
    outputs = {}
    for n in widths:
        rows = [logits]
        for owner in owners:
            tiles = prefix_view(owner, n // 32) if n < widths[-1] else owner
            dst = ttnn.reshape(tiles, (1, 1, n, hidden))
            if dst.buffer_address() != owner.buffer_address():
                raise RuntimeError("Prompt tap changed storage on reshape")
            rows.append(dst)
        outputs[n] = tuple(rows)
    return owners, outputs
