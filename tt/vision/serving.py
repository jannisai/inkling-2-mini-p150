# SPDX-License-Identifier: MIT
"""A request's images, as the serving adapter needs them (host code: torch, numpy; no ttnn, no vLLM).

The vLLM TT runner hands a prefill these lists, one entry per batch row, each entry None (no images) or a list
with one element per image of that request:

    pixel_values             float32 [rows * cols, 40, 40, 3], or None when vLLM kept the tensor back because the
                             image lies inside a prefix it reuses
    image_grid_thw           [1, rows, cols] (or None with the tensor)
    mm_placeholder_offsets   first prompt position of the image
    mm_placeholder_lengths   number of positions (= rows * cols)
    mm_identifiers           vLLM's content hash of the image. Runners that do not pass it: the image is then
                             identified by a hash of its pixels ("pixels:..."), which serves the store and the
                             prefix cache's keys within the adapter. The scheduler's question before a hit
                             (confirm_prefix_cache_hit) names vLLM's hash, which then matches nothing: image
                             prompts are served correctly but without prefix-cache hits on such a runner.

ImageStore keeps the tower's rows per identifier, so an image whose tensor was kept back can still be put into a
full prefill (the prefix cache falls back to one when it holds no state for the reused prefix), and an image that
comes again is not encoded again.
"""
import collections
import hashlib
import time

import torch

from . import prompt as _prompt


IMAGE_TOKEN_ID = _prompt.IMAGE_TOKEN_ID          # the placeholder looked for when a runner gives no placeholder ranges


class MissingImage(RuntimeError):
    """The request refers to an image by identifier only and its rows are no longer kept."""
    request_error = True                # for tt/prefix_cache.py: not a failure of keeping states


class ImageStore:
    def __init__(self, tower, capacity_bytes=512 << 20, log=None):
        self.tower, self.capacity = tower, int(capacity_bytes)
        self.rows_by_id, self.bytes = collections.OrderedDict(), 0
        self.stats = collections.Counter()
        self.seconds = 0.0
        self.log = log or (lambda line: None)

    def rows(self, identifier, pixel_values, grid, length=None):
        """[rows * cols, D] float32 for one image. pixel_values None: from the store or MissingImage."""
        kept = self.rows_by_id.get(identifier) if identifier is not None else None
        if kept is not None:
            self.rows_by_id.move_to_end(identifier)
            self.stats["images from the store"] += 1
            out = kept
        elif pixel_values is None:
            raise MissingImage(f"image {identifier!r} arrived without pixels and its rows are not kept")
        else:
            grid = tuple(int(v) for v in torch.as_tensor(grid).reshape(-1).tolist())
            rows, cols = grid[-2], grid[-1]
            t0 = time.time()
            out = self.tower.features(torch.as_tensor(pixel_values), [(rows, cols)]).to(torch.float32)
            seconds = time.time() - t0
            self.seconds += seconds
            self.stats["images encoded"] += 1
            self.stats["image tokens encoded"] += out.shape[0]
            self.log(f"vision tower: {rows} x {cols} = {out.shape[0]} image tokens in {seconds:.2f} s")
            if identifier is not None:
                self._put(identifier, out)
        if length is not None and out.shape[0] != int(length):
            raise ValueError(f"image {identifier!r}: {out.shape[0]} rows for {length} prompt positions")
        return out

    def _put(self, identifier, rows):
        size = rows.numel() * rows.element_size()
        if size > self.capacity:
            return
        self.rows_by_id[identifier] = rows
        self.bytes += size
        while self.bytes > self.capacity:
            _, old = self.rows_by_id.popitem(last=False)
            self.bytes -= old.numel() * old.element_size()
            self.stats["images dropped from the store"] += 1


class RequestImages:
    """One request's images: where they stand in the prompt and how to get their rows."""

    def __init__(self, spans, identifiers, items):
        self.spans, self.identifiers, self._items = list(spans), list(identifiers), list(items)
        self.text_from = _prompt.text_only_from(self.spans)
        self.tokens = sum(length for _, length in self.spans)

    def keys(self, token_ids):
        """What the prefix cache compares for this prompt (prompt.cache_keys)."""
        return _prompt.cache_keys(token_ids, self.spans, self.identifiers)

    def rows(self, store):
        """[self.tokens, D] float32: every image's rows in prompt order (encoded now, or from the store)."""
        parts = [store.rows(identifier, pixels, grid, length)
                 for (_, length), identifier, (pixels, grid) in zip(self.spans, self.identifiers, self._items)]
        return torch.cat(parts)

    def splice(self, store, n, bucket):
        """(keep [S, 1], filled [S, D]) for a prefill of n tokens padded to `bucket` (prompt.splice)."""
        return _prompt.splice(n, self.spans, self.rows(store), bucket)


def _row(mm, name, r):
    column = mm.get(name)
    if column is None or r >= len(column):
        return None
    return column[r]


def pixel_identifier(pixel_values, grid):
    """An identifier for an image from what the tower sees of it: its patches and its grid."""
    values = torch.as_tensor(pixel_values).to(torch.float32).contiguous()
    h = hashlib.blake2b(digest_size=16)
    h.update(repr(tuple(int(v) for v in torch.as_tensor(grid).reshape(-1).tolist())).encode())
    h.update(values.numpy().tobytes())
    return "pixels:" + h.hexdigest()


def request_images(mm, r, token_ids=None):
    """The images of batch row r from the runner's keyword arguments `mm` (see the module text), or None when the
    row has none. token_ids: the row's prompt, used only if the runner gave no placeholder ranges."""
    pixels, grids = _row(mm, "pixel_values", r), _row(mm, "image_grid_thw", r)
    offsets, lengths = _row(mm, "mm_placeholder_offsets", r), _row(mm, "mm_placeholder_lengths", r)
    identifiers = _row(mm, "mm_identifiers", r)
    count = max((len(x) for x in (pixels, grids, offsets, lengths, identifiers) if x is not None), default=0)
    if count == 0:
        return None
    full = lambda x: list(x) if x is not None else [None] * count            # noqa: E731
    pixels, grids, offsets, lengths, identifiers = (full(x) for x in (pixels, grids, offsets, lengths, identifiers))
    if any(len(x) != count for x in (pixels, grids, offsets, lengths, identifiers)):
        raise ValueError("the image fields of a request have different numbers of items")
    if any(o is None for o in offsets) or any(n is None for n in lengths):
        if token_ids is None:
            raise ValueError("no placeholder ranges and no prompt to find them in")
        spans = _prompt.spans_of(token_ids, IMAGE_TOKEN_ID)
        if len(spans) != count:
            raise ValueError(f"{count} images for {len(spans)} runs of image placeholders in the prompt")
    else:
        spans = [(int(o), int(n)) for o, n in zip(offsets, lengths)]
    identifiers = [pixel_identifier(p, g) if i is None and p is not None else i
                   for i, p, g in zip(identifiers, pixels, grids)]
    order = sorted(range(count), key=lambda i: spans[i][0])
    return RequestImages([spans[i] for i in order], [identifiers[i] for i in order],
                         [(pixels[i], grids[i]) for i in order])


def images_of_items(mm_items):
    """The same from the scheduler's question before a prefix-cache hit: mm_items = [(identifier, offset, length,
    modality), ...]. No pixels: only good for keys and text_from."""
    images = sorted(((int(o), int(n), ident) for ident, o, n, modality in mm_items if modality == "image"))
    if len(images) != len(mm_items):
        raise ValueError("a request with a modality other than image")
    if not images:
        return None
    return RequestImages([(o, n) for o, n, _ in images], [ident for _, _, ident in images], [(None, None)] * len(images))


class NoImages:
    """An image prefill without an image: every row is kept and nothing is put in. For the warm-up, which has to
    run the prefill's image operations once per bucket."""
    spans, identifiers, text_from, tokens = (), (), 0, 0

    def __init__(self, width):
        self.width = int(width)

    def keys(self, token_ids):
        return _prompt.cache_keys(token_ids, [], [])

    def splice(self, store, n, bucket):
        return _prompt.splice(n, [], torch.zeros(0, self.width), bucket)
