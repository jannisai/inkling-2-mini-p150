# SPDX-License-Identifier: MIT
"""Where image rows go in a prompt.

The chat template writes one placeholder token (200054, "<|unused_200054|>") per image:
    <|message_user|><|content_image|><|unused_200054|><|end_message|>
Before the model runs, each placeholder becomes rows * cols placeholders (one per 40x40-pixel image token, raster
order). The model embeds the prompt as usual and then replaces the embedding rows at those positions by the vision
tower's rows; the tower's rows do not pass the embedding norm. Everything after that is the text model, unchanged:
an image token costs what a text token costs, and counts against the context length.

A span is (offset, length): `length` consecutive prompt positions starting at `offset` that belong to one image.
Pure host code (numpy / torch), used by the serving adapter and by the tests.
"""
import hashlib

import numpy as np

from .image import IMAGE_TOKEN_ID


def expand(token_ids, grids, image_token_id=IMAGE_TOKEN_ID):
    """One placeholder per image -> rows * cols placeholders. Returns (token ids, spans)."""
    out, spans, image = [], [], 0
    for t in token_ids:
        if int(t) != image_token_id:
            out.append(int(t))
            continue
        if image >= len(grids):
            raise ValueError(f"the prompt has more image placeholders than the {len(grids)} images given")
        rows, cols = grids[image]
        spans.append((len(out), rows * cols))
        out.extend([image_token_id] * (rows * cols))
        image += 1
    if image != len(grids):
        raise ValueError(f"{len(grids)} images for {image} image placeholders in the prompt")
    return out, spans


def spans_of(token_ids, image_token_id=IMAGE_TOKEN_ID):
    """Runs of placeholders in an expanded prompt. Only for prompts whose images are separated by other tokens (the
    chat template's are); a caller that knows the per-image ranges should pass those instead."""
    spans, start = [], None
    for i, t in enumerate(list(token_ids) + [None]):
        if t is not None and int(t) == image_token_id:
            start = i if start is None else start
        elif start is not None:
            spans.append((start, i - start))
            start = None
    return spans


def check_spans(n, spans):
    end = 0
    for offset, length in spans:
        if offset < end or length < 1 or offset + length > n:
            raise ValueError(f"image spans {list(spans)} do not fit a prompt of {n} tokens in order")
        end = offset + length
    return sum(length for _, length in spans)


def splice(n, spans, image_rows, bucket=None):
    """The two tensors the prefill needs to put image rows into the embedded prompt, h = h * keep + filled:
        keep   float32 [S, 1]   0 at image positions, 1 elsewhere (padding rows included)
        filled float32 [S, D]   the image rows at their positions, 0 elsewhere
    n: prompt tokens; S = bucket or n; image_rows [sum of span lengths, D] in span order (torch)."""
    import torch
    total = check_spans(n, spans)
    if image_rows.shape[0] != total:
        raise ValueError(f"{image_rows.shape[0]} image rows for {total} image positions")
    size = n if bucket is None else int(bucket)
    if size < n:
        raise ValueError(f"bucket {size} is shorter than the prompt ({n})")
    keep = torch.ones(size, 1, dtype=torch.float32)
    filled = torch.zeros(size, image_rows.shape[1], dtype=torch.float32)
    at = 0
    for offset, length in spans:
        keep[offset:offset + length] = 0.0
        filled[offset:offset + length] = image_rows[at:at + length].to(torch.float32)
        at += length
    return keep, filled


def chunk_images(spans, rows, start, count, bucket):
    """Return splice tensors only for images intersecting this chunk."""
    local, pieces = [], []
    offset = 0
    for position, length in spans:
        first, end = max(start, position), min(start + count, position + length)
        if first < end:
            local.append((first - start, end - first))
            pieces.append(rows[offset + first - position:offset + end - position])
        offset += length
    if not pieces:
        return None
    import torch
    return splice(count, local, torch.cat(pieces), bucket)


def cache_keys(token_ids, spans, identifiers):
    """What the prefix cache compares instead of the token ids when a prompt has images: every image's positions
    hold the same placeholder token, so two prompts with different images have equal token ids. Text positions keep
    their token id; position j of an image holds a negative number derived from the image's identifier (vLLM's
    content hash of the item) and j. int32 [len(token_ids)].
    31 bits per position: this is the second check behind the scheduler's own block hashes, which already include
    the identifier, so a wrong hit needs both to collide."""
    keys = np.asarray([int(t) for t in token_ids], dtype=np.int32)
    check_spans(len(keys), spans)
    if len(identifiers) != len(spans):
        raise ValueError(f"{len(identifiers)} image identifiers for {len(spans)} images")
    for (offset, length), identifier in zip(spans, identifiers):
        if identifier is None:
            raise ValueError("an image without an identifier cannot be told apart from another image")
        seed = hashlib.blake2b(str(identifier).encode(), digest_size=16).digest()
        for j in range(length):
            h = hashlib.blake2b(seed + j.to_bytes(4, "little"), digest_size=4).digest()
            keys[offset + j] = -1 - (int.from_bytes(h, "little") & 0x7FFFFFFF) % 0x7FFFFFFF
    return keys


def text_only_from(spans):
    """The first position after which the prompt holds no image token. A cached prefix can be continued by decode
    steps only from here on: a decode step embeds a token, it has no image row to put in its place."""
    return max((offset + length for offset, length in spans), default=0)
