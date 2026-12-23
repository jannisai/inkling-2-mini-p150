# SPDX-License-Identifier: MIT
"""Receive a verified vocabulary once and draw directly from its BF16 words."""

import ctypes
from pathlib import Path


class Lookup:
    def __init__(self, measured, width, library=None):
        import numpy as np
        self.width = width
        self.pitch = (width + 31) // 32 * 32
        self.score = np.ascontiguousarray(measured, dtype=np.float32).reshape(-1).copy()
        if (not 0 < width <= self.pitch <= 1048576 or self.score.shape != (65536,)
                or not np.isfinite(self.score).all() or np.abs(self.score).max() > 200.):
            raise ValueError("Invalid measured vocabulary")
        self.mass = np.exp(self.score.astype(np.float64))
        self.lib = ctypes.CDLL(str(library or Path(__file__).with_name('_target_cdf.so')))
        ptr, i32 = ctypes.c_void_p, ctypes.c_int
        self.lib.first_max.restype = self.lib.categorical.restype = i32
        self.lib.first_max.argtypes = [ptr, ptr, i32, i32, i32, ptr]
        self.lib.categorical.argtypes = [ptr, ptr, i32, ctypes.c_double]
        self.lib.coupled.restype = i32
        self.lib.coupled.argtypes = [ptr, ptr, i32, ctypes.c_double, i32, i32, ctypes.c_double, i32]

    def coupled(self, x, u, pair, token):
        import numpy as np
        a,b,qa=pair
        if (x.ndim != 1 or len(x) != self.pitch or x.dtype != np.uint16
                or not x.flags.c_contiguous or not x.flags.aligned
                or not 0 <= a < self.width or not 0 <= b < self.width or token not in (a,b)):
            raise ValueError("Invalid pair or serialized target row")
        v = self.lib.coupled(x.ctypes.data, self.mass.ctypes.data, self.width, u, a,b,qa,token)
        if not 0 <= v < self.width:
            raise RuntimeError("Two-candidate correction failed")
        return v


    def winners(self, x):
        import numpy as np
        if (x.ndim != 2 or x.shape[1] != self.pitch or x.dtype != np.uint16
                or not x.flags.c_contiguous or not x.flags.aligned or not 1 <= len(x) <= 32):
            raise ValueError("Invalid serialized target matrix")
        ids = np.empty((len(x), 1), dtype=np.int32)
        if self.lib.first_max(x.ctypes.data, self.score.ctypes.data, len(x),
                              self.pitch, self.width, ids.ctypes.data):
            raise RuntimeError("Winner reduction failed")
        return ids

    def draw(self, x, u):
        import numpy as np
        if (x.ndim != 1 or len(x) != self.pitch or x.dtype != np.uint16
                or not x.flags.c_contiguous or not x.flags.aligned):
            raise ValueError("Invalid serialized target row")
        v = self.lib.categorical(x.ctypes.data, self.mass.ctypes.data, self.width, u)
        if not 0 <= v < self.width:
            raise RuntimeError("Invalid target draw")
        return v


def ingest(engine, matrices, first, stride):
    """Record unpadded row counts, maintaining physical slot order."""
    import torch
    import numpy as np
    lut = engine.model.sample_lookup
    taken = []
    at = first
    for tensor in matrices:
        if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
            raise ValueError("Raw output must be a contiguous BF16 matrix")
        data = tensor.view(torch.int16).numpy().view(np.uint16).reshape(-1, lut.pitch)
        ids = lut.winners(data)
        taken.append(torch.from_numpy(ids))
        if stride <= 0 or len(data) % stride:
            raise ValueError("Incomplete verification group")
        for base in range(0, len(data), stride):
            if at >= engine.batch:
                raise ValueError("Too many verified slots")
            engine.sample_rows[at] = data[base:base+stride]
            at += 1
    return torch.cat(taken, 0).long()


def verified(adapter, picked, rescore, audit):
    """Return verified full distributions in scheduler order."""
    spec = adapter._spec
    engine = spec.engine
    lut = engine.model.sample_lookup
    if not engine.pending or not picked:
        raise RuntimeError("Missing verification output")
    rows = []
    visited = set()
    for i, n in picked.items():
        slot = spec.submitted[i]
        if slot in visited or not 0 <= slot < engine.batch or n < 1 or engine.live[slot] != n:
            raise RuntimeError("Invalid physical slot for sampled verification")
        visited.add(slot)
        data = engine.sample_rows.get(slot)
        if data is None or n > len(data):
            raise RuntimeError("Missing target scores in this verification")
        rows.extend(data[:n])
    if audit:
        import numpy as np
        baseline = rescore(adapter, picked).numpy()
        if baseline.shape != (len(rows), lut.width):
            raise RuntimeError("Wrong size of verification reference")
        for j, r in enumerate(rows):
            x = lut.score[r[:lut.width]]
            if not np.array_equal(x.view('u4'), baseline[j].view('u4')):
                raise RuntimeError(f"Different logit bits on verified row {j}, "
                                   f"max error {np.max(abs(x-baseline[j]))}")
        engine.checked_logits = getattr(engine, 'checked_logits', 0) + len(rows) * lut.width
    return rows, lut


def anchor_targets(spec, rows):
    """Provide the standard vLLM sampler with all rows in scheduler order."""
    import torch
    import numpy as np
    engine = spec.engine
    lut = engine.model.sample_lookup
    slots = spec.submitted[:rows]
    if (not engine.pending or not 1 <= rows <= engine.batch or len(slots) != rows
            or len(set(slots)) != rows):
        raise RuntimeError("Invalid sampled batch at fallback")
    out = np.empty((rows, 1, lut.width), dtype=np.float32)
    for i, s in enumerate(slots):
        if not 0 <= s < engine.batch or engine.live[s] < 1:
            raise RuntimeError("Inactive anchor")
        buf = engine.sample_rows.get(s)
        if buf is None or len(buf) < engine.live[s]:
            raise RuntimeError("Missing target anchor")
        out[i, 0] = lut.score[buf[0, :lut.width]]
    return torch.from_numpy(out)
