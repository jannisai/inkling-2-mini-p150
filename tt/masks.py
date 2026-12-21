# SPDX-License-Identifier: MIT
"""Host-built prefill context, static per sequence length (allocated during the eager prefill warmup, before the
decode trace exists, so nothing in the prefill path allocates behind a live trace):
  * rel tables [S,S] f32: e_idx[s,t] = clamp(s-t, 0, E-1) and valid[s,t] = 1{0 <= s-t < E}. The attention turns
    them into chunked one-hots on the device (see Attention.prefill): a dense [S,E,S] one-hot would be 17 GB at S=2048.
  * additive causal mask [1,S,S]."""
import torch


def make_rel_tables(S, rel_extent):
    """(e_idx [S,S], valid [S,S]) f32 for the relative-position bias of a length-S prefill."""
    dist = torch.arange(S)[:, None] - torch.arange(S)[None, :]
    valid = (dist >= 0) & (dist < rel_extent)
    return dist.clamp(0, rel_extent - 1).float(), valid.float()


def make_attention_mask(S, window=None):
    """[1,S,S] f32 additive mask: 0 where 0 <= q-k < window (window None: unbounded), -inf elsewhere."""
    dist = torch.arange(S)[:, None] - torch.arange(S)[None, :]
    keep = (dist >= 0) if window is None else ((dist >= 0) & (dist < window))
    m = torch.zeros(1, S, S)
    m.masked_fill_(~keep.unsqueeze(0), torch.finfo(torch.float32).min)
    return m
