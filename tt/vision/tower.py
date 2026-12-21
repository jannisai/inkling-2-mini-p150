# SPDX-License-Identifier: MIT
"""The checkpoint's vision tower on the host (torch): image patches -> one row of the language model's width per
image token. Implementation: original, written for this port; checked against transformers 5.24.1
(Inkling2VisionModel) with shared weights.

Weights are read under their checkpoint names (`model.visual.*`, 422 tensors in Inkling-2-Mini):

    backbone.embeddings.patch_embedding.weight   [1024, 1200]   linear, no bias; input (y, x, channel) of a 20x20 patch
    backbone.embeddings.position_embedding       [32*32, 1024]  learned grid, resampled bilinearly per image
    backbone.embeddings.class_embedding, cls_position_embedding   [1024] each
    backbone.ln_pre.{weight,bias}
    backbone.layers.N.{ln_1,ln_2}.{weight,bias}, self_attn.{q,k,v,out}_proj.{weight,bias},
                      mlp.{c_fc,c_proj}.{weight,bias}, {ls_1,ls_2}.gamma                    N = 0..22
    proj_in.weight [4096, 4096], proj_out.weight [2304, 4096]     no bias

Per image with a grid of rows x cols image tokens (40x40 pixels each):

    2*rows x 2*cols native patches of 20x20, ordered token by token (the four patches of one token are adjacent)
    x = patch_embedding(patch) + position(resampled grid);  sequence = [class row] + patches
    x = ln_pre(x)
    23 times:  x += ls_1 * attention(ln_1(x));  x += ls_2 * mlp(ln_2(x))
               attention: 16 heads of 64, all rows see all rows of the same image, rotary positions (row, col) with
               patches counted from 1 and the class row at (0, 0); mlp: 1024 -> 4096 -> gelu -> 1024
    token row = proj_out(gelu(proj_in(concat of its four patch rows)))            -> [rows * cols, 2304]

Images do not see each other, so each is run on its own.
"""
import math
import re

import torch
import torch.nn.functional as F

PREFIX = "model.visual."


def checkpoint_keys(index):
    """The tower's tensor names in a checkpoint index (any iterable of names)."""
    return sorted(k for k in index if k.startswith(PREFIX))


# transformers (Inkling2VisionModel) module name -> checkpoint name without the prefix: the inverse of the renames
# transformers applies when it loads the checkpoint. Only for comparisons with that reference.
_REFERENCE_NAMES = [
    (r"^embeddings\.position_embedding\.weight$", "backbone.embeddings.position_embedding"),
    (r"^embeddings\.", "backbone.embeddings."),
    (r"^pre_layernorm\.", "backbone.ln_pre."),
    (r"^merger\.linear_1\.", "proj_in."),
    (r"^merger\.linear_2\.", "proj_out."),
    (r"^layers\.(\d+)\.layernorm_before\.", r"backbone.layers.\1.ln_1."),
    (r"^layers\.(\d+)\.layernorm_after\.", r"backbone.layers.\1.ln_2."),
    (r"^layers\.(\d+)\.mlp\.fc1\.", r"backbone.layers.\1.mlp.c_fc."),
    (r"^layers\.(\d+)\.mlp\.fc2\.", r"backbone.layers.\1.mlp.c_proj."),
    (r"^layers\.(\d+)\.lambda_1$", r"backbone.layers.\1.ls_1.gamma"),
    (r"^layers\.(\d+)\.lambda_2$", r"backbone.layers.\1.ls_2.gamma"),
    (r"^layers\.(\d+)\.", r"backbone.layers.\1."),
]


def checkpoint_name(reference_name):
    for pattern, target in _REFERENCE_NAMES:
        new, n = re.subn(pattern, target, reference_name)
        if n:
            return new
    raise KeyError(reference_name)


def _patch_attention(q, k, v, *, elements=1_048_576, workspace=True):
    """Compute complete, unmasked attention in blocks of queries to bound CPU memory."""
    n, heads, dim = q.shape
    step = max(1, elements // (heads * n))
    if n <= step:
        scores = torch.einsum("qhd,khd->hqk", q, k) * (dim ** -0.5)
        probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
        return torch.einsum("hqk,khd->qhd", probabilities, v)
    # Keep every key of the image in each softmax. A four-query block
    # over all heads repeatedly streams the full key and value arrays
    # for a 4K-token image. Process one head at a time for long grids
    # so a larger block of queries can reuse its two matrices.
    group = 1 if step < 32 else heads
    # Keep enough rows per multiply while using several heads at once
    # on intermediate grids. Only the checkpoint BF16 CPU inference
    # path reuses the FP32 softmax buffer between query blocks.
    workspace = (
        workspace
        and q.device.type == "cpu"
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and (not torch.is_grad_enabled() or not any(t.requires_grad for t in (q, k, v)))
    )
    if group == 1:
        if workspace and heads == 16 and elements >= 16 * n:
            group = 4 if n <= 3072 else 2 if n <= 6144 else 1
        step = min(128, max(1, elements // (n * group)))
    # A square grid plus the class token can leave a one-query tail.
    # torch.bmm then uses a matrix-vector reduction with a different
    # rounding order. Distribute that tail over the last two blocks.
    blocks = (n + step - 1) // step
    boundary = (blocks - 1) * step
    if n - boundary == 1 and step >= 4:
        boundary -= step // 2
    result = torch.empty_like(q, memory_format=torch.contiguous_format)
    if workspace:
        scratch = torch.empty(group * step * n, dtype=torch.float32, device=q.device)
    for first in range(0, heads, group):
        block = slice(first, first + group)
        qt = q[:, block].transpose(0, 1)
        if workspace:
            qt = qt.contiguous()
        kt = k[:, block].permute(1, 2, 0).contiguous()
        vt = v[:, block].transpose(0, 1).contiguous()
        start = 0
        for j in range(blocks):
            stop = n if j == blocks - 1 else min((j + 1) * step, boundary)
            scores = torch.bmm(qt[:, start:stop], kt)
            scores.mul_(dim ** -0.5)
            if workspace:
                tmp = scratch[:scores.numel()].view_as(scores)
                tmp.copy_(scores)
                torch.softmax(tmp, dim=-1, out=tmp)
                p = scores.copy_(tmp)
            else:
                p = torch.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
            del scores
            result[start:stop, block] = torch.bmm(p, vt).transpose(0, 1)
            del p
            start = stop
    return result


class VisionTower:
    def __init__(self, weights, num_heads=16, rope_theta=10000.0, eps=1e-5, dtype=torch.float32):
        """weights: {name without the 'model.visual.' prefix: tensor}."""
        w = {k: v.to(dtype) for k, v in weights.items()}
        e = "backbone.embeddings."
        self.patch_weight = w[e + "patch_embedding.weight"]
        self.hidden = self.patch_weight.shape[0]
        self.patch = math.isqrt(self.patch_weight.shape[1] // 3)
        if 3 * self.patch * self.patch != self.patch_weight.shape[1]:
            raise ValueError(f"patch embedding of width {self.patch_weight.shape[1]} is not 3 * p * p")
        self.position = w[e + "position_embedding"].reshape(-1, self.hidden)
        self.side = math.isqrt(self.position.shape[0])
        self.class_row = w[e + "class_embedding"] + w[e + "cls_position_embedding"]
        self.ln_pre = (w["backbone.ln_pre.weight"], w["backbone.ln_pre.bias"])
        ids = {int(m.group(1)) for k in w if (m := re.match(r"backbone\.layers\.(\d+)\.", k))}
        if ids != set(range(len(ids))):
            raise ValueError(f"vision layers {sorted(ids)} are not 0..n-1")
        self.layers = [{k[len(p):]: v for k, v in w.items() if k.startswith(p)}
                       for p in (f"backbone.layers.{n}." for n in range(len(ids)))]
        self.proj_in, self.proj_out = w["proj_in.weight"], w["proj_out.weight"]
        self.merge = math.isqrt(self.proj_in.shape[1] // self.hidden)
        self.out_width = self.proj_out.shape[0]
        self.num_heads, self.head_dim = num_heads, self.hidden // num_heads
        self.eps, self.dtype = eps, dtype
        quarter = self.head_dim // 2                                               # width of one axis: half the head
        self.inv_freq = 1.0 / (rope_theta ** (torch.arange(0, quarter, 2, dtype=torch.float32) / quarter))

    @classmethod
    def from_checkpoint(cls, checkpoint, **kwargs):
        """checkpoint: tt.weights.InklingCheckpoint (or anything with `.index` and `.get(name)`)."""
        weights = {k[len(PREFIX):]: checkpoint.get(k) for k in checkpoint_keys(checkpoint.index)}
        kwargs.setdefault("dtype", weights["backbone.embeddings.patch_embedding.weight"].dtype)
        return cls(weights, **kwargs)

    @property
    def pixels_per_token(self):
        return self.patch * self.merge

    # ---- the pieces ------------------------------------------------------------------------------------
    def patch_order(self, rows, cols):
        """(y, x) of every native patch in sequence order: token by token in raster order, and inside a token its
        merge x merge patches in raster order. int64 [rows*cols*merge*merge, 2]."""
        m = self.merge
        ty, tx, py, px = torch.meshgrid(torch.arange(rows), torch.arange(cols), torch.arange(m), torch.arange(m),
                                        indexing="ij")
        return torch.stack([(ty * m + py).reshape(-1), (tx * m + px).reshape(-1)], dim=-1)

    def position_rows(self, yx, height, width):
        """The learned side x side grid resampled to height x width patches (bilinear, half-pixel centres, edge
        values repeated), read at the positions yx. -> [len(yx), hidden]."""
        def axis(index, size):
            src = (index.to(torch.float32) + 0.5) * self.side / size - 0.5
            low = torch.floor(src)
            frac = src - low
            lo, hi = low.long().clamp(0, self.side - 1), (low.long() + 1).clamp(0, self.side - 1)
            return lo, hi, 1.0 - frac, frac
        y0, y1, wy0, wy1 = axis(yx[:, 0], height)
        x0, x1, wx0, wx1 = axis(yx[:, 1], width)
        table, s = self.position.to(torch.float32), self.side
        rows = (table[y0 * s + x0] * (wy0 * wx0)[:, None] + table[y0 * s + x1] * (wy0 * wx1)[:, None]
                + table[y1 * s + x0] * (wy1 * wx0)[:, None] + table[y1 * s + x1] * (wy1 * wx1)[:, None])
        return rows.to(self.dtype)

    def rotary(self, yx_with_class):
        """(cos, sin) [N, head_dim]: the first half of each head turns with the column, the second with the row;
        channel pairs (2i, 2i+1) share an angle."""
        angle = yx_with_class[:, :, None].to(torch.float32) * self.inv_freq                 # [N, 2, head_dim/4]
        angle = torch.cat([angle[:, 1], angle[:, 0]], dim=-1).repeat_interleave(2, dim=-1)
        return angle.cos(), angle.sin()

    @staticmethod
    def _turn(x, cos, sin):
        """x [N, heads, head_dim] in float32."""
        pairs = x.reshape(*x.shape[:-1], -1, 2)
        swapped = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).reshape(x.shape)
        return x * cos[:, None, :] + swapped * sin[:, None, :]

    def _attention(self, x, w, cos, sin):
        n, h, d = x.shape[0], self.num_heads, self.head_dim
        q = F.linear(x, w["self_attn.q_proj.weight"], w["self_attn.q_proj.bias"]).reshape(n, h, d)
        k = F.linear(x, w["self_attn.k_proj.weight"], w["self_attn.k_proj.bias"]).reshape(n, h, d)
        v = F.linear(x, w["self_attn.v_proj.weight"], w["self_attn.v_proj.bias"]).reshape(n, h, d)
        q = self._turn(q.float(), cos, sin).to(x.dtype)
        k = self._turn(k.float(), cos, sin).to(x.dtype)
        out = _patch_attention(q, k, v).reshape(n, h * d)
        return F.linear(out, w["self_attn.out_proj.weight"], w["self_attn.out_proj.bias"])

    def _layer(self, x, w, cos, sin):
        y = F.layer_norm(x, (self.hidden,), w["ln_1.weight"], w["ln_1.bias"], self.eps)
        x = x + w["ls_1.gamma"] * self._attention(y, w, cos, sin)
        y = F.layer_norm(x, (self.hidden,), w["ln_2.weight"], w["ln_2.bias"], self.eps)
        y = F.linear(F.gelu(F.linear(y, w["mlp.c_fc.weight"], w["mlp.c_fc.bias"])),
                     w["mlp.c_proj.weight"], w["mlp.c_proj.bias"])
        return x + w["ls_2.gamma"] * y

    # ---- one image / several ---------------------------------------------------------------------------
    def embed(self, pixel_values, rows, cols):
        """pixel_values [rows*cols, P, P, 3] (P = pixels_per_token) -> the tower's input rows [1 + 4*rows*cols, hidden]
        (before ln_pre) and the patch positions."""
        m, p = self.merge, self.patch
        t = rows * cols
        if tuple(pixel_values.shape) != (t, m * p, m * p, 3):
            raise ValueError(f"pixel_values {tuple(pixel_values.shape)} for a {rows} x {cols} grid of {m * p}-pixel tokens")
        tiles = pixel_values.to(self.dtype).reshape(t, m, p, m, p, 3).permute(0, 1, 3, 2, 4, 5).reshape(t * m * m, p * p * 3)
        yx = self.patch_order(rows, cols)
        x = F.linear(tiles, self.patch_weight) + self.position_rows(yx, rows * m, cols * m)
        return torch.cat([self.class_row[None, :], x]), yx

    @torch.no_grad()
    def image_features(self, pixel_values, rows, cols):
        """One image: pixel_values [rows*cols, P, P, 3] -> [rows*cols, out_width], rows in raster order of the tokens."""
        x, yx = self.embed(pixel_values, rows, cols)
        x = F.layer_norm(x, (self.hidden,), self.ln_pre[0], self.ln_pre[1], self.eps)
        cos, sin = self.rotary(torch.cat([torch.zeros(1, 2, dtype=yx.dtype), yx + 1]))
        for w in self.layers:
            x = self._layer(x, w, cos, sin)
        merged = x[1:].reshape(rows * cols, self.merge * self.merge * self.hidden)
        return F.linear(F.gelu(F.linear(merged, self.proj_in)), self.proj_out)

    @torch.no_grad()
    def features(self, pixel_values, grids):
        """pixel_values [T, P, P, 3] (torch or numpy) holding the images' tokens one after the other, grids
        [(rows, cols), ...] -> [T, out_width]."""
        pixel_values = torch.as_tensor(pixel_values)
        if sum(r * c for r, c in grids) != pixel_values.shape[0]:
            raise ValueError(f"{pixel_values.shape[0]} patches for grids {list(grids)}")
        out, at = [], 0
        for rows, cols in grids:
            out.append(self.image_features(pixel_values[at:at + rows * cols], rows, cols))
            at += rows * cols
        return torch.cat(out) if out else torch.zeros(0, self.out_width, dtype=self.dtype)
