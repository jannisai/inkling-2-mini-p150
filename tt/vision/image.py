# SPDX-License-Identifier: MIT
"""Pixels for the vision tower: one 40x40 RGB patch per image token.

Image preprocessing follows the reference Inkling2ImageProcessor in Transformers 5.24.1.

    no resize;  rows = ceil(H / 40), cols = ceil(W / 40)
    the image sits top-left; the missing pixels to the right and below hold -1 on the 0..255 scale
    transparency is composited on a checkerboard of 8-pixel squares (204 where (y//8 + x//8) is even, else 153)
    value = (pixel - 127.5) / 127.5                     (so real pixels are in [-1, 1], padding is -1.00784)
    patches in raster order, each [40, 40, 3] (y, x, channel)

Native preprocessing needs only NumPy. The optional serving resize uses Pillow.
"""
import math

import numpy as np

PATCH = 40                      # pixels per image token on each side (native patch 20 x merge 2)
PAD_VALUE = -1.0                # on the 0..255 scale, before the normalisation
IMAGE_TOKEN_ID = 200054         # "<|unused_200054|>", the placeholder each image token takes in the prompt
MAX_IMAGE_TOKENS = 4095         # per image, as the model is served upstream


def grid(height, width, patch=PATCH):
    """(rows, cols) of image tokens for an image of height x width pixels."""
    if height < 1 or width < 1:
        raise ValueError(f"image of {height} x {width} pixels")
    return math.ceil(height / patch), math.ceil(width / patch)


def token_count(height, width, patch=PATCH):
    rows, cols = grid(height, width, patch)
    return rows * cols


def max_image_tokens(context):
    """The most tokens one image can have in a prompt that fits a context of `context` tokens. An upper bound for
    any shape of image: the image's tokens are part of the prompt, so no accepted prompt holds more."""
    return max(1, min(MAX_IMAGE_TOKENS, int(context)))


def fit_size(height, width, budget=MAX_IMAGE_TOKENS):
    """Largest aspect-preserving (height, width) within a whole-patch budget, without upscaling."""
    if budget < 1:
        raise ValueError("image token budget must be positive")
    if token_count(height, width) <= budget:
        return height, width
    short, long = sorted((height, width))

    def other(side):
        return max(1, (side * short + long // 2) // long)

    # Each side rounds up independently to whole patches. A single scale
    # based on the pixel count can still exceed the budget by a whole row.
    lo, hi = 1, min(long, budget * PATCH)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if token_count(other(mid), mid) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return (other(lo), lo) if width >= height else (lo, other(lo))


def prepare_upload(image, *, resize=False):
    """Enforce the serving limit before allocating float patches. Never modify the caller's image."""
    if hasattr(image, "convert") and hasattr(image, "mode"):
        width, height = image.size
    else:
        height, width = np.asarray(image).shape[:2]
    rows, cols = grid(height, width)
    if rows * cols <= MAX_IMAGE_TOKENS:
        return image
    if not resize:
        raise ValueError(f"an image of {rows} x {cols} = {rows * cols} image tokens; the limit is "
                         f"{MAX_IMAGE_TOKENS} per image ({PATCH} x {PATCH} pixels per token)")

    from PIL import Image

    out_h, out_w = fit_size(height, width)
    if not isinstance(image, Image.Image) or image.mode not in ("RGB", "RGBA", "L", "LA"):
        image = Image.fromarray(to_rgb(image))
    return image.resize((out_w, out_h), Image.Resampling.LANCZOS, reducing_gap=3.0)


def largest_grid(budget):
    """(rows, cols), rows <= cols, of the image with the most tokens that does not exceed `budget` tokens and is no
    more elongated than 1:2. For sizing a stand-in image; real images may have any shape."""
    budget = max(1, min(MAX_IMAGE_TOKENS, int(budget)))
    side = math.isqrt(budget)
    best = max(range(max(1, -(-side // 2)), side + 1), key=lambda rows: (rows * (budget // rows), rows))
    return best, budget // best


def _checkerboard(height, width):
    y = np.arange(height)[:, None] // 8
    x = np.arange(width)[None, :] // 8
    return np.where((y + x) % 2 == 0, 204, 153).astype(np.int32)[:, :, None]


def to_rgb(image):
    """uint8 [H, W, 3] from a PIL image or an array ([H, W], [H, W, 1], [H, W, 3] or [H, W, 4], uint8)."""
    if hasattr(image, "convert") and hasattr(image, "mode"):                       # PIL
        has_alpha = getattr(image, "has_transparency_data", None)
        if has_alpha is None:                                                      # Pillow < 10.1
            has_alpha = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
        image = np.asarray(image.convert("RGBA" if has_alpha else "RGB"))
    a = np.asarray(image)
    if a.dtype != np.uint8:
        raise TypeError(f"image array must be uint8, got {a.dtype}")
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3 or a.shape[2] not in (1, 3, 4):
        raise ValueError(f"image array must be [H, W], [H, W, 1], [H, W, 3] or [H, W, 4], got {a.shape}")
    if a.shape[2] == 1:
        return np.repeat(a, 3, axis=2)
    if a.shape[2] == 3:
        return np.ascontiguousarray(a)
    rgba = a.astype(np.int32)
    alpha = rgba[:, :, 3:4]
    out = (rgba[:, :, :3] * alpha + _checkerboard(a.shape[0], a.shape[1]) * (255 - alpha) + 127) // 255
    return out.astype(np.uint8)


def patchify(rgb, patch=PATCH):
    """uint8 [H, W, 3] -> (float32 [rows * cols, patch, patch, 3], (rows, cols))."""
    height, width, _ = rgb.shape
    rows, cols = grid(height, width, patch)
    canvas = np.full((rows * patch, cols * patch, 3), PAD_VALUE, dtype=np.float32)
    canvas[:height, :width] = rgb
    canvas = (canvas - np.float32(127.5)) / np.float32(127.5)
    tiles = canvas.reshape(rows, patch, cols, patch, 3).transpose(0, 2, 1, 3, 4)
    return np.ascontiguousarray(tiles.reshape(rows * cols, patch, patch, 3)), (rows, cols)


def preprocess(images, patch=PATCH):
    """images: a sequence of PIL images / uint8 arrays. Returns (pixel_values float32 [T, patch, patch, 3] with the
    images' patches one after the other, grids [(rows, cols), ...]), T = sum(rows * cols)."""
    values, grids = [], []
    for image in images:
        v, g = patchify(to_rgb(image), patch)
        values.append(v)
        grids.append(g)
    if not values:
        return np.zeros((0, patch, patch, 3), dtype=np.float32), []
    return np.concatenate(values), grids
