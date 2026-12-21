"""Logical token positions and private page mappings for single-slot long context."""


def decode_pages(position, block_size, pages):
    """Present the local ring in chronological order, including the current physical page."""
    if position < 0 or block_size < 1 or pages < 1:
        raise ValueError("Invalid decode page geometry")
    first = max(0, position // block_size + 1 - pages)
    return position - first * block_size, [(first + i) % pages for i in range(pages)]


def prefill_ring_pages(start, valid_rows, bucket, block_size, ring_pages):
    """Return physical write pages and the input slice when the bucket exceeds the ring."""
    if (start < 0 or block_size < 1 or start % block_size or ring_pages < 1
            or not 0 < valid_rows <= bucket):
        raise ValueError("Invalid sliding prefill page geometry")
    live = (valid_rows + block_size - 1) // block_size
    padded = (bucket + block_size - 1) // block_size
    first = max(0, live - ring_pages)
    crop = padded > ring_pages
    stop = live if crop else padded
    physical = [((start // block_size + i) % ring_pages) if i < live else -1
                for i in range(first, stop)]
    return physical, (first * block_size, live * block_size) if crop else None


def replay_ring_pages(start, valid_rows, bucket, block_size, ring_pages):
    """A fixed-size page table with the same writes as a cropped prefill.

    Never map two virtual pages to one physical page in the same fill.
    The final partially populated page must be written in full. Earlier
    rows outside the final ring and rows past that page are suppressed.
    """
    pages, crop = prefill_ring_pages(start, valid_rows, bucket, block_size, ring_pages)
    if crop is None:
        return pages
    leading = crop[0] // block_size
    trailing = (bucket + block_size - 1) // block_size - crop[1] // block_size
    return [-1] * leading + pages + [-1] * trailing


class ChunkRows(int):
    """Number of valid rows, with the absolute position of the first row."""

    def __new__(cls, rows, start):
        obj = super().__new__(cls, rows)
        obj.start = start
        return obj


def history_prefix(conv, x):
    """Prepend a tile of history; convolution state stores the newest row first."""
    import ttnn
    zero = ttnn.zeros((1, 1, 32 - (conv.k - 1), x.shape[-1]), device=x.device(),
                      layout=ttnn.TILE_LAYOUT, dtype=x.dtype)
    state = ttnn.typecast(conv.state, x.dtype) if conv.state.dtype != x.dtype else conv.state
    rows = [state[:, :, j:j+1, :] for j in reversed(range(conv.k - 1))]
    return ttnn.concat([zero, *rows, x], dim=2)


def zero_prefix(x):
    import ttnn
    zeros = ttnn.zeros((1, 1, 32, x.shape[-1]), dtype=x.dtype, device=x.device(), layout=ttnn.TILE_LAYOUT)
    return ttnn.concat([zeros, x], dim=2)


def cached_heads(cache, first, stop, block):
    """Read chronological full pages, allowing one wrap in a sliding visit."""
    import ttnn
    count = (stop - first) // block
    page = (first // block) % cache.shape[0]
    if not 0 < count <= cache.shape[0]:
        raise ValueError("History exceeds this visit's cache")
    take = min(count, cache.shape[0] - page)
    segments = [cache[page:page+take]]
    if take < count:
        segments.append(cache[:count-take])
    pages = segments[0] if len(segments) == 1 else ttnn.concat(segments, dim=0)
    if pages.dtype != ttnn.bfloat16:
        pages = ttnn.typecast(pages, ttnn.bfloat16)
    heads = ttnn.permute(pages, (1, 0, 2, 3))
    return ttnn.reshape(heads, (1, cache.shape[1], count * block, cache.shape[3]))


def attend_chunk(attn, xq, xk, xv, bundle, rows):
    """Device SDPA over cached and current keys with absolute relative bias and a per-query sink."""
    import torch
    import ttnn
    from .kernels.prefill_relative import bias_rows

    cfg = attn.config
    size, heads, kv, dim = xq.shape[-2], cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
    offset, block = getattr(rows, 'start', 0), attn.block_size
    window = cfg.sliding_window if cfg.is_sliding else 0
    begin = max(0, (offset - window) // block * block) if window else 0
    device = xq.device()
    q = attn._q(xq, size, qb=bundle)
    k, v = attn._kv(xk, xv, False, rows)
    gain = None
    sink = (attn._seg(bundle, "sink") if bundle is not None else
            ttnn.matmul(xq, attn.weights.w_sink, compute_kernel_config=attn.ck, dtype=ttnn.float32))
    sink = ttnn.permute(ttnn.reshape(sink, (size, heads)), (1, 0))
    q = ttnn.permute(q, (1, 0, 2))
    if not window and offset + size > cfg.log_scaling_n_floor:
        positions = torch.arange(offset + 1, offset + size + 1, dtype=torch.float32)
        tau = 1 + cfg.log_scaling_alpha * torch.log((positions / cfg.log_scaling_n_floor).clamp_min(1))
        gain = ttnn.from_torch(tau.reshape(1, size, 1), device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32)
        q = ttnn.mul(q, gain)
    rel = attn._rel_bias(xq, qb=bundle, gain=gain)
    q = ttnn.unsqueeze(ttnn.mul(q, cfg.scaling, dtype=ttnn.bfloat16), 0)
    if not window and offset >= 32768:
        out = stream_global(attn, q, k, v, rel, sink, offset)
        gate = attn._seg(bundle, "gate") if bundle is not None else None
        return attn._out(out, xq, size, gate_pre=gate), (k, v)
    zero = ttnn.zeros((1, kv, 32, dim), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    def join(cache, current):
        chunks = [zero]
        if offset > begin:
            chunks.append(cached_heads(cache, begin, offset, block))
        chunks.append(ttnn.unsqueeze(ttnn.typecast(ttnn.permute(current, (1, 0, 2)), ttnn.bfloat16), 0))
        return ttnn.concat(chunks, dim=2)
    keys, values = join(attn.kv_cache[0], k), join(attn.kv_cache[1], v)
    outputs = []
    tokens = offset - begin + size
    # Bound transient mask allocation as history grows.
    stride = min(size, max(32, min(256, 16_777_216 // (heads * tokens) // 32 * 32)))
    for i in range(0, size, stride):
        end = min(i + stride, size)
        bias = bias_rows(rel[i:end], offset - begin + i, tokens, window=window)
        sink_col = ttnn.reshape(sink[:, i:end], (heads, end - i, 1))
        sink_tile = ttnn.pad(sink_col, [(0, 0), (0, 0), (0, 31)], -10000.)
        mask = ttnn.unsqueeze(ttnn.typecast(ttnn.concat([sink_tile, bias], dim=2), ttnn.bfloat16), 0)
        config = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
                                       q_chunk_size=32, k_chunk_size=32, exp_approx_mode=False)
        outputs.append(ttnn.transformer.scaled_dot_product_attention(
            q[:, :, i:end, :], keys, values, is_causal=False, attn_mask=mask, scale=1.,
            program_config=config, compute_kernel_config=attn.ck_sdpa))
    out = outputs[0] if len(outputs) == 1 else ttnn.concat(outputs, dim=2)
    out = ttnn.typecast(ttnn.permute(ttnn.reshape(out, (heads, size, dim)), (1, 0, 2)), ttnn.float32)
    gate = attn._seg(bundle, "gate") if bundle is not None else None
    return attn._out(out, xq, size, gate_pre=gate), (k, v)

def stream_global(attn, query, current_k, current_v, relative, sinks, offset):
    """Online softmax over a fixed-size historical slab. Only the last extent keys need a relative bias."""
    import ttnn
    from .kernels.prefill_relative import bias_rows
    _, heads, size, dim = query.shape
    kv = attn.config.num_kv_heads
    group = heads // kv
    block = attn.block_size
    recent = max(0, (offset - attn.config.rel_extent) // block * block)
    import os
    fast_far = os.getenv("INKLING_NATIVE_FAR") == "1" and recent > 0
    if fast_far:
        maximum_all = ttnn.reshape(sinks, (heads, size, 1))
        mass_all = ttnn.ones_like(maximum_all)
        numerator_all = ttnn.zeros((heads, size, dim), dtype=ttnn.float32,
                                   layout=ttnn.TILE_LAYOUT, device=query.device())
        tile = int(os.getenv("INKLING_FAR_KEY_TILE", "32"))
        if tile not in (32, 64, 128):
            raise ValueError("Historical SDPA tiles must contain 32, 64, or 128 keys")
        far_ck = attn.ck_sdpa
        if os.getenv("INKLING_FAR_HIFI4") == "1":
            from .attention.operations import matmul_ck
            far_ck = matmul_ck(ttnn.MathFidelity.HiFi4)
        for pos in range(0, recent, 16384):
            stop = min(pos + 16384, recent)
            keys, values = (cached_heads(cache, pos, stop, block) for cache in attn.kv_cache)
            y, log_weight, fraction = far_summary(query, keys, values, far_ck, key_chunk=tile)
            log_weight = ttnn.reshape(log_weight, (heads, size, 1))
            fraction = ttnn.reshape(fraction, (heads, size, 1))
            y = ttnn.reshape(y, (heads, size, dim))
            next_max = ttnn.maximum(maximum_all, log_weight)
            old = ttnn.exp(ttnn.subtract(maximum_all, next_max))
            new = ttnn.exp(ttnn.subtract(log_weight, next_max))
            mass_all = ttnn.add(ttnn.mul(mass_all, old), ttnn.mul(fraction, new))
            numerator_all = ttnn.add(ttnn.mul(numerator_all, old), ttnn.mul(y, new))
            maximum_all = next_max
    outputs = []
    for i in range(0, size, 128):
        end = min(size, i + 128)
        n = end - i
        q = ttnn.reshape(query[:, :, i:end, :], (kv, group * n, dim))
        if fast_far:
            maximum, mass, numerator = (x[:, i:end, :] for x in (maximum_all, mass_all, numerator_all))
        else:
            maximum = ttnn.reshape(sinks[:, i:end], (heads, n, 1))
            mass = ttnn.ones_like(maximum)
            numerator = ttnn.zeros((heads, n, dim), device=query.device(),
                                   layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32)
        def update(keys, values, bias=None):
            nonlocal maximum, mass, numerator
            width = keys.shape[-2]
            kt = ttnn.permute(ttnn.reshape(keys, (kv, width, dim)), (0, 2, 1))
            values = ttnn.reshape(values, (kv, width, dim))
            scores = ttnn.reshape(ttnn.matmul(q, kt, dtype=ttnn.float32, compute_kernel_config=attn.ck),
                                  (heads, n, width))
            if bias is not None:
                scores = ttnn.add(scores, bias)
            next_max = ttnn.maximum(maximum, ttnn.max(scores, dim=-1, keepdim=True))
            rescale = ttnn.exp(ttnn.subtract(maximum, next_max))
            weights = ttnn.exp(ttnn.subtract(scores, next_max))
            mass = ttnn.add(ttnn.mul(mass, rescale), ttnn.sum(weights, dim=-1, keepdim=True))
            w = ttnn.reshape(weights, (kv, group*n, width))
            part = ttnn.matmul(w, values, dtype=ttnn.float32, compute_kernel_config=attn.ck)
            numerator = ttnn.add(ttnn.mul(numerator, rescale), ttnn.reshape(part, (heads, n, dim)))
            maximum = next_max
        for pos in range(0, 0 if fast_far else recent, 4096):
            stop = min(pos + 4096, recent)
            update(*(cached_heads(cache, pos, stop, block) for cache in attn.kv_cache))
        def tail(cache, rows):
            history = cached_heads(cache, recent, offset, block)
            current = ttnn.unsqueeze(ttnn.typecast(ttnn.permute(rows, (1, 0, 2)), ttnn.bfloat16), 0)
            return ttnn.concat([history, current], dim=2)
        bias = bias_rows(relative[i:end], offset-recent+i, offset-recent+size, window=0)
        update(tail(attn.kv_cache[0], current_k), tail(attn.kv_cache[1], current_v), bias)
        outputs.append(ttnn.div(numerator, mass))
    result = outputs[0] if len(outputs) == 1 else ttnn.concat(outputs, dim=1)
    return ttnn.permute(result, (1, 0, 2))

def far_summary(query, keys, values, ck, key_chunk=32):
    """Return a historical block's normalized numerator, normalizing log weight, and real weight fraction.

    Add a tile-aligned group of zero keys. Their values are zero on the model channels and one on an auxiliary
    channel. For B extra keys it gives p = B / (B + Z) from the same softmax as the model output.
    The padded channels are transient and never stored in the sequence cache.
    """
    import math
    import ttnn

    device = query.device()
    _, hkv, width, dim = keys.shape
    def pad32(x):
        return ttnn.pad(x, [(0,0),(0,0),(0,0),(0,32)], 0.)
    def zeros(shape):
        return ttnn.zeros(shape, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
    augmented_q = pad32(query)
    dummy_k = zeros((1, hkv, key_chunk, dim+32))
    auxiliary = ttnn.ones((1, hkv, key_chunk, 32), dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
    dummy_v = ttnn.concat([zeros((1, hkv, key_chunk, dim)), auxiliary], dim=3)
    k = ttnn.concat([dummy_k, pad32(keys)], dim=2)
    v = ttnn.concat([dummy_v, pad32(values)], dim=2)
    pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
                                q_chunk_size=min(key_chunk, query.shape[2]), k_chunk_size=key_chunk, exp_approx_mode=False)
    augmented = ttnn.transformer.scaled_dot_product_attention(augmented_q, k, v, is_causal=False,
                    scale=1., program_config=pc, compute_kernel_config=ck)
    y = ttnn.typecast(augmented[:, :, :, :dim], ttnn.float32)
    p = ttnn.typecast(augmented[:, :, :, dim:dim+1], ttnn.float32)
    return y, ttnn.rsub(ttnn.log(p), math.log(key_chunk)), ttnn.rsub(p, 1.)
