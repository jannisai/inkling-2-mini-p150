# SPDX-License-Identifier: MIT
"""Store only the precision consumed by the packed DSpark input mixer."""

import os

import ttnn


class DraftFeatures(list):
    """Four independent prompt taps. Only the copy handed to DSpark is rounded."""

    def append(self, hidden):
        if hidden.dtype != ttnn.float32:
            raise ValueError("The target feature must be an FP32 activation")
        super().append(ttnn.typecast(hidden, ttnn.bfloat16))


def prompt_features(model):
    if (getattr(model, "pool_global", False) and os.getenv("INKLING_PACKED_MTP") == "1"
            and os.getenv("INKLING_NARROW_PROMPT_FEATURES") == "1"
            and os.getenv("INKLING_DRAFT_MIX") == "1"
            and os.getenv("INKLING_DRAFT_PROMPT_IO") in ("mix", "both")):
        return DraftFeatures()
    return []
