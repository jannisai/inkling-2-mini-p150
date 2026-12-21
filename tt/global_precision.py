# SPDX-License-Identifier: MIT
"""Selective cache precision for the eight global visits of Inkling-2-Mini."""

import os

GLOBAL_VISITS = ((5, 0), (11, 0), (11, 1), (11, 2), (17, 0), (17, 1), (17, 2), (23, 0))


def chosen_blocks(layout):
    """Read the selection once before allocating a cache, including on each fork."""
    selection = os.getenv("INKLING_GLOBAL_RESTORE", "")
    if not selection:
        return frozenset()
    if tuple(layout) != GLOBAL_VISITS:
        raise ValueError("Selected global cache precision needs the eight expected global visits")
    blocks = selection.split("-")
    if len(blocks) > 4 or len(set(blocks)) != len(blocks) or any(
        len(code) != 2 or code[0] not in "kv" or code[1] not in "01234567" for code in blocks
    ):
        raise ValueError("Use up to four distinct K or V visit codes, for example k7-k0")
    if (os.getenv("INKLING_GLOBAL_KEY_BFP4") != "1" or os.getenv("INKLING_GLOBAL_VALUE_BFP8") == "1"
            or os.getenv("INKLING_SLIDING_BFP8") != "1" or os.getenv("INKLING_LONG_PRECISION") != "compact"):
        raise ValueError("Selected precision needs compact BFP4 global keys and values and BFP8 sliding caches")
    return frozenset((*GLOBAL_VISITS[int(item[1])], item[0]) for item in blocks)
