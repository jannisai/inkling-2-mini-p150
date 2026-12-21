# SPDX-License-Identifier: MIT
"""Bounded RoPE storage for one long, speculative request.

Keep absolute positions and frequencies. Only the device lookup table is
windowed. The extra rows contain every angle a verification block can read
while crossing a boundary, including the eight rows of the next draft.
"""

PAGE = 4096
PAD = 32


def angles(freq, base, span):
    import torch

    theta = torch.arange(base, base + span + PAD)[:, None] * freq
    return torch.cat([theta.cos().repeat(1, 2), theta.sin().repeat(1, 2)], dim=1)


class DraftAngles:
    def __init__(self, capacity, freq):
        if not PAGE < capacity <= 1048576 or capacity % 32:
            raise ValueError("Invalid rotary table length")
        self.capacity = capacity
        self.freq = freq
        self.base = 0

    def select(self, position, upload):
        """Install the next table into the same allocation before submitting the control."""
        if not 0 <= position <= self.capacity:
            raise ValueError("Invalid position for the draft angle page")
        start = min(position, self.capacity - 1) // PAGE * PAGE
        if start != self.base:
            upload(angles(self.freq, start, PAGE))
            self.base = start
        return start
