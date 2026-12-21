# SPDX-License-Identifier: MIT
"""Measured interleaved expert buffers on the 11 by 10 P150 worker grid."""

import os

# 0 means all partials fit. A positive value places one in this many
# partials in SRAM and compacts the rest in DRAM. The smaller column
# strip makes room for the live rows on each down worker.
_LAYOUT = {
    # tokens: (padded groups, column tiles per strip, row spacing)
    128: (256, 24, 0),
    512: (256, 24, 0),
    1024: (384, 24, 0),
    2048: (640, 12, 0),
    4096: (1152, 12, 2),
    8192: (2176, 12, 4),
}


def expert_layout(tokens, groups, width, block, grid, banks, burst, raw):
    """Return (down strip, spacing) or None to preserve the original DRAM path.

    The gate needs the packed eight-bank schedule to fit the 8192-row
    input. Other core counts, block sizes and prefetch overrides must
    choose their existing program without an extra L1 allocation.
    """
    option = _LAYOUT.get(tokens)
    if (option is None or groups != option[0] or width != 2304 or block != 32
            or grid != (11, 10) or banks != 8 or not burst or raw):
        return None
    if (os.getenv("INKLING_PREFILL_EXPERT_L1") != "1" or os.getenv("INKLING_GATE_BANKS") != "auto"
            or os.getenv("INKLING_GATE_STRIP") != "24" or os.getenv("INKLING_GATE_PAIR") == "1"
            or os.getenv("INKLING_GATE_EARLY") != "long" or os.getenv("INKLING_EXPERT_PREFETCH") != "auto"
            or os.getenv("INKLING_EXPERT_PROBE", "0") != "0"):
        return None
    return option[1:]
