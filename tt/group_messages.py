# SPDX-License-Identifier: MIT
"""Group complete message bundles for independent RMS normalization."""


def joint_units(replies, capacity, normalize, wrap):
    """Keep one contiguous slice per request. A failed batch uses the existing per-row path."""
    width = len(replies[0]) if replies else 0
    if not width or width > capacity or any(len(row) != width for row in replies):
        return replies
    count = capacity // width
    result = []
    for lo in range(0, len(replies), count):
        group = replies[lo:lo + count]
        normalized, eps = normalize([t for row in group for t in row])
        if normalized is None:
            result.extend(group)
            continue
        if len(normalized) != width * len(group):
            raise ValueError("A message is missing its normalized row")
        for j, row in enumerate(group):
            result.append(wrap(row, normalized[j * width:(j + 1) * width], eps))
    return result
