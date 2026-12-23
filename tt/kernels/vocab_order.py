# SPDX-License-Identifier: MIT
"""Compress the measured order of the target softcap over all BF16 inputs."""

from typing import NamedTuple


class ScoreOrder(NamedTuple):
    zero_plus: int
    zero_minus: int
    start: int
    words: tuple[int, ...]


def compress(values):
    """Return a checked order table, or None to retain the separate softcap.

    For the central part of the range the positive and negative magnitudes
    increase strictly. Tiny magnitudes round to zero. A 64-entry lookup handles
    saturation, including non-monotone rounding. The whole order is compared
    with the device result, so every tie must also agree.
    """
    import torch

    if values.numel() != 65536 or not torch.isfinite(values).all():
        return None
    measured = values.reshape(2, 32768)
    zero = (measured == 0).sum(1) - 1
    changed = (measured[0] != measured[0, -1]).nonzero()
    if not len(changed):
        return None
    start = int(changed[-1, 0]) + 1 - 56
    if not 1024 <= start <= 32704 or not bool(((zero >= 0) & (zero < start)).all()):
        return None

    high = measured[0, start:start+64].unique(sorted=True, return_inverse=True)[1]
    mag = torch.arange(32768)
    ranks = mag.expand(2, -1).clone()
    ranks[:, start:start+64] = high + start
    ranks[:, start+64:] = high[-1] + start
    ranks = torch.where(ranks <= zero[:, None], 0, ranks)
    # A worker may skip a candidate once the positive raw magnitude
    # cannot beat its current winner.
    if bool((ranks[0] > mag).any()):
        return None
    ranks[1].neg_()
    if not torch.equal(measured.unique(sorted=True, return_inverse=True)[1],
                       ranks.unique(sorted=True, return_inverse=True)[1]):
        return None
    words = tuple(sum(int(high[i+k]) << (8*k) for k in range(4)) for i in range(0, 64, 4))
    return ScoreOrder(int(zero[0]), int(zero[1]), start, words)


def device_order(device, cap, observer=None):
    """Run once during loading, before the decoder records a trace."""
    import torch
    import ttnn
    from .logit_softcap import apply

    raw = torch.arange(65536, dtype=torch.int64).short()
    x = ttnn.from_torch(raw.view(torch.bfloat16).reshape(1, 1, 1, -1), dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT, device=device)
    if not torch.equal(ttnn.to_torch(x).reshape(-1).view(torch.int16), raw):
        return None
    values = ttnn.to_torch(apply(x, float(cap)))
    if observer is not None:
        observer(values)
    return compress(values)


def eligible(width, rows):
    """Full 200,058-token target vocabulary only. Other heads keep their own math."""
    return width == 200058 and 1 <= rows <= 32
