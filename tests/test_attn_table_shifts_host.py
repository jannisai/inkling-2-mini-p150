"""attn_row.shifted_table_host: the window tile the readers take for key tile j at position pos (tile a(j)+1 of
shift sigma, where E-1-pos+32j = 32a + sigma; zero outside the tensor) holds the reversed table's columns
E-1-pos+32j .. +31, zero outside 0..E-1 (decode60 round 23)."""
import importlib.util
from pathlib import Path

import torch

_PATH = Path(__file__).resolve().parents[1] / "tt" / "kernels" / "attn_row.py"
_spec = importlib.util.spec_from_file_location("attn_row_host", _PATH)
attn_row = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(attn_row)


def window_from_shifts(shifted, pos, j, extent):
    tiles = extent // 32 + 1
    base = extent - 1 - pos + 32 * j
    a, sigma = base // 32, base % 32                      # floor division, as the readers' arithmetic shift
    u = a + 1
    if not 0 <= u < tiles:
        return torch.zeros(16, 32)
    return shifted[0, 0, 32 * sigma:32 * sigma + 16, 32 * u:32 * u + 32]


def window_from_definition(table, pos, j, extent):
    out = torch.zeros(16, 32)
    for x in range(32):
        c = extent - 1 - pos + 32 * j + x
        if 0 <= c < extent:
            out[:, x] = table[:, c]
    return out


def test_windows_match_the_definition():
    gen = torch.Generator().manual_seed(3)
    E = attn_row.EXTENT
    proj = torch.randn(16, E, generator=gen)
    scale = 128 ** -0.5
    table = attn_row.table_host(proj, scale).reshape(16, E)
    shifted = attn_row.shifted_table_host(proj, scale)
    assert tuple(shifted.shape) == (1, 1, 1024, (E // 32 + 1) * 32)
    for sigma in range(32):
        assert torch.count_nonzero(shifted[0, 0, 32 * sigma + 16:32 * sigma + 32]) == 0   # rows 16..31 zero
    for pos in (0, 1, 5, 31, 32, 33, 470, 1000, 1022, 1023, 1024, 1087, 1215, 2047, 3000):
        lo = max(0, pos - E + 1)
        for j in range(max(0, lo // 32 - 2), pos // 32 + 2):
            got = window_from_shifts(shifted, pos, j, E)
            want = window_from_definition(table, pos, j, E)
            assert torch.equal(got, want), (pos, j)
