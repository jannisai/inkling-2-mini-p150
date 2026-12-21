# SPDX-License-Identifier: MIT
"""Partition complete LM head tiles and route their scores back to token order."""

from dataclasses import dataclass


# Eleven lanes in each of eight DRAM banks. Every lane reads two
# 32-token tiles from the same bank in each iteration.
BANKS = 8
STRIP = 2
LANES = 11
GROUP = BANKS * STRIP * 32


def choose(width, hot, ranking):
    """Use only the frozen draft ranks. Retain all original 16-value exponent groups."""
    if (ranking["vocabulary"] != width or hot % GROUP or
            min(hot, width - hot) < LANES * GROUP):
        raise ValueError("Both vocabulary partitions must cover all eleven lanes per bank")
    scores = [0.] * ((width + 31) // 32)
    for ids in (ranking["ids"], ranking["special"]):
        if len(set(ids)) != len(ids) or not all(type(t) is int and 0 <= t < width for t in ids):
            raise ValueError("Expected distinct in-vocabulary token IDs")
    for i, token in enumerate(ranking["ids"]):
        scores[token // 32] += (i + 7.) ** (-.9)
    for token in ranking["special"]:
        scores[token // 32] += 1.
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    split = hot // 32
    return tuple(sorted(order[:split])), tuple(sorted(order[split:]))


def map_size(width):
    """Every writer on both programs must reserve the same number of argument words.

    TTNN may reuse a cached program with new runtime values. Capacity depends
    only on the final vocabulary, including the final partial tile. The size
    is also a compile-time key so two different capacities cannot alias.
    """
    return STRIP * ((width + LANES * GROUP - 1) // (LANES * GROUP))


def destinations(width, tiles, start, count, stride):
    """Map two same-bank tiles per iteration. A one-past-end sentinel suppresses a write."""
    capacity = map_size(width)
    if start < 0 or count < 0 or count * STRIP > capacity or stride != BANKS * STRIP:
        raise ValueError("Invalid vocabulary writer span")
    sentinel = (width + 31) // 32
    out = [sentinel] * capacity
    for i in range(count):
        for j in range(STRIP):
            k = start + i * stride + j * BANKS
            if k < len(tiles):
                out[i * STRIP + j] = tiles[k]
    return out


@dataclass(frozen=True)
class MixedHead:
    width: int
    parts: tuple

    def __post_init__(self):
        # Check once at load, never once per decoded token.
        all_tiles = [tile for _, tiles in self.parts for tile in tiles]
        if (len(self.parts) != 2 or sorted(all_tiles) != list(range((self.width + 31) // 32))
                or any(w.width != 32 * len(tiles) for w, tiles in self.parts)):
            raise ValueError("Every vocabulary tile needs one owner")
