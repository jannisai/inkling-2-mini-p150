# SPDX-License-Identifier: Apache-2.0
"""Apply a small, fixed affine calibration to the two DSpark heads at load time."""

from hashlib import sha256
from pathlib import Path

from safetensors import safe_open
import torch


def fold(rows, ids, fit, strength):
    """The common rank-32 adjustment acts on h+z, so it enters both matrices.

    h is the draft hidden row. z is the Markov prediction including its bias.
    Preserve the source projection and use its original dtype for each copy.
    """
    base = torch.empty_like(rows)
    correction = torch.empty_like(rows)
    extra = torch.empty(len(ids), dtype=torch.float32)
    for start in range(0, len(rows), 2048):
        sl = slice(start, start + 2048)
        w = rows[sl].float()
        bias = w @ fit["offset"]
        if "token" in fit:
            bias += fit["token"][ids[sl]]
        common = 0.0
        if "plane" in fit:
            directions = w @ fit["plane"].T
            common = directions @ fit["basis"].T
            bias -= directions @ fit["center"]
        base[sl] = w + strength * (w * fit["base"] + common)
        correction[sl] = w + strength * (w * fit["corr"] + common)
        extra[sl] = strength * bias
    return base, correction, extra


def calibrated_heads(path, ranking, rows, ids):
    """Read the P150 fit only for the exact ranked vocabulary used in testing."""
    d, r = 2304, 32
    shapes = dict(base=(d,), corr=(d,), offset=(d,), basis=(d, r), center=(r,), plane=(r, d))
    expected = {"version": "inkling-v1", "ranking_sha256": sha256(Path(ranking).read_bytes()).hexdigest()}
    if rows.shape != (32768, d) or len(ids) != len(rows):
        raise ValueError("DSpark calibration requires the fixed 32K shortlist")
    with safe_open(path, framework="pt", device="cpu") as src:
        if src.metadata() != expected or set(src.keys()) != set(shapes):
            raise ValueError("Wrong DSpark calibration or ranking")
        fit = {}
        for name, shape in shapes.items():
            item = src.get_slice(name)
            if tuple(item.get_shape()) != shape or item.get_dtype() != "F32":
                raise ValueError(f"Invalid DSpark calibration tensor {name}")
            value = src.get_tensor(name)
            if not torch.isfinite(value).all():
                raise ValueError(f"Non-finite DSpark calibration tensor {name}")
            fit[name] = value
    return fold(rows, ids, fit, 0.75)
