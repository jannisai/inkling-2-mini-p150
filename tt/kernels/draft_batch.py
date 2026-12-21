# SPDX-License-Identifier: MIT
"""Packed DSpark blocks. Model row order is slot-major except at the final
language head, where all first choices precede all second choices.
"""
from copy import copy
from pathlib import Path

import torch
import ttnn

from .worker_grid import row_major_workers


def _run(name, count, tensors, constants, formats, scratch, extra=(), flags=()):
    device = tensors[0].device()
    grid = device.compute_with_storage_grid_size()
    n = min(count, grid.x * grid.y)
    coords, cores = row_major_workers(grid.x, n, grouped=True)
    ptrs = [t.buffer_address() for t in tensors]
    args = [(core, [i, *ptrs, *extra]) for i, core in enumerate(coords)]
    ct = [*constants, n, *flags]
    for t in formats:
        ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    kernel = ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_suffix("") / name),
                                   core_ranges=cores, compile_time_args=ct, runtime_args=args, defines=[],
                                   config=ttnn.ReaderConfigDescriptor())
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=scratch)
    cb = ttnn.CBDescriptor(core_ranges=cores, total_size=scratch, format_descriptors=[fmt])
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb]))


def _check(t, shape):
    if (tuple(t.shape) != shape or t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT
            or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
        raise ValueError(f"Required BF16 DRAM tiles of shape {shape}, got {t.shape} {t.dtype} {t.layout}")


def _ctrl(t, batch):
    if (tuple(t.shape) != (batch, 16) or t.dtype != ttnn.int32 or t.layout != ttnn.ROW_MAJOR_LAYOUT
            or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
        raise ValueError("Expected one 16-word DRAM control row for each sequence")


def markov_row(state, token, words, index=0):
    """Tile and concatenate a previous state and the embedding named by one proposal row."""
    _check(state, (1,1,1,256))
    for x, dtype in ((token,ttnn.uint32),(words,ttnn.bfloat16)):
        if (x.device()!=state.device() or len(x.shape)!=2 or x.dtype!=dtype
                or x.layout!=ttnn.ROW_MAJOR_LAYOUT or x.memory_config()!=ttnn.DRAM_MEMORY_CONFIG):
            raise ValueError("Expected DRAM vocabulary and previous token")
    if token.shape[1] not in (1,16) or not 0<=index<token.shape[0] or words.shape[1]!=256:
        raise ValueError("Invalid rank-256 Markov lookup")
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1,1,1,512]),ttnn.bfloat16,ttnn.TILE_LAYOUT,
                                         state.device(),ttnn.DRAM_MEMORY_CONFIG)
    _run("markov.cpp",16,[state,token,words,out],[4*token.shape[1],words.shape[0]],
         [state,token,words],2112,[index])
    return out


class BatchMetadata:
    def __init__(self, table, capacity, rows, batch, window, k_chunk=32, *, local_ring=0, angle_page=None):
        from .draft_angles import PAGE
        self.angle_page = angle_page
        if angle_page is not None and capacity != angle_page.capacity:
            raise ValueError("Rotary table capacity does not match the slot")
        span = capacity if angle_page is None else PAGE
        limit = 262144 if angle_page is None else 1048576
        if (not 2 <= rows <= 8 or (rows >= 4 and batch != 1) or not 1 <= batch <= 16 or not 32 <= capacity <= limit or capacity % 32
                or tuple(table.shape) != (span + 32, 256) or table.layout != ttnn.ROW_MAJOR_LAYOUT
                or table.dtype != ttnn.float32 or table.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
            raise ValueError("Invalid batch, capacity or angle table")
        self.table, self.capacity, self.rows, self.batch, self.window = table, capacity, rows, batch, window
        # The leading slot shares its position and device allocation with
        # solo verification. The other slots may be at unrelated offsets.
        self.angle_pages = [angle_page]
        self.angle_tables = [table]
        if angle_page is not None and batch > 1:
            from .draft_angles import DraftAngles, angles
            initial = angles(angle_page.freq, 0, PAGE)
            for _ in range(batch - 1):
                self.angle_pages.append(DraftAngles(capacity, angle_page.freq))
                self.angle_tables.append(ttnn.from_torch(initial, device=table.device(),
                                                         dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT))
        device = table.device()
        self.control = ttnn.zeros((batch, 16), device=device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.anchor = ttnn.zeros((1, batch), device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

        def pair(m, n, dtype, count=1):
            return tuple(ttnn.zeros((count, 1, m, n), device=device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
                         for _ in range(2))
        self.context = pair(batch * rows, 128, ttnn.float32)
        self.query = pair(batch * 8, 128, ttnn.float32)
        if k_chunk not in (32,64,128,256):
            raise ValueError("Unsupported key chunk size")
        # Keep the eight scratch keys in the last 32 rows. Any gap
        # between the committed keys and this tile remains masked.
        # Only physical strides change. Positions still index the original
        # RoPE table, whose extent is the logical capacity plus one tile.
        self.ring = 4096 if capacity > 4096 else 0
        self.pitch = ((self.ring or capacity) + 32 + k_chunk - 1) // k_chunk * k_chunk
        if local_ring and (local_ring != 1024 or local_ring != window or capacity <= window):
            raise ValueError("A compact local draft ring needs the 1024-position DSpark window")
        self.local_ring = local_ring
        self.local_pitch = ((local_ring + 32 + k_chunk - 1) // k_chunk * k_chunk
                            if local_ring else self.pitch)
        self.masks = self._masks()

    def _masks(self):
        return tuple(ttnn.zeros((self.batch, 1, 32, length), device=self.table.device(),
                                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
                     for length in (self.pitch, self.local_pitch))

    def pitches(self):
        """Physical KV lengths for the two local and one global DSpark blocks."""
        return (self.local_pitch, self.pitch, self.local_pitch)

    def prefix(self, pitch):
        """A second attention mask layout sharing angles, controls and anchors."""
        if not 64 <= pitch < self.pitch or pitch % 32:
            raise ValueError("Invalid prefix pitch")
        short = copy(self)
        short.pitch = pitch
        short.local_pitch = min(self.local_pitch, pitch)
        short.masks = short._masks()
        return short

    def submit(self, triples, count=None, anchor=None):
        if count is not None and self.batch == 1:
            triples = [(triples, count, anchor)]
        if (len(triples) != self.batch or any(start < 0 or keep < 0 or keep > self.rows or
                start + keep > self.capacity or token < 0 for start, keep, token in triples)):
            raise ValueError("Invalid DSpark batch descriptor")
        control = torch.tensor([[*row] + [0] * 13 for row in triples], dtype=torch.int32)
        if self.angle_page is not None:
            for i, (start, _, _) in enumerate(triples):
                def upload(page, table=self.angle_tables[i]):
                    data = ttnn.from_torch(page, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
                    ttnn.copy_host_to_device_tensor(data, table)

                control[i, 3] = self.angle_pages[i].select(start, upload)
        host = ttnn.from_torch(control, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(host, self.control)

    def prepare(self):
        # Prefix views of this object can have fewer live slots.
        tensors = [self.control, self.table, *self.context, *self.query, *self.masks, self.anchor,
                   *self.angle_tables[1:self.batch]]
        jobs = 8 * ((self.rows * self.batch + 31) // 32 + (self.batch + 3) // 4)
        jobs += self.batch * ((self.pitch + self.local_pitch) // 32)
        _run("control.cpp", jobs, tensors, [self.batch, self.rows, self.pitch - 32, self.window],
             [self.control, self.table, self.context[0], self.masks[0], self.anchor], self.batch * 64 + 4096,
             flags=[self.ring, self.local_ring, self.local_pitch, int(self.angle_page is not None)])


def store(kv, anchors, caches, last, control, first_slot=0, *, prefix=None, ring=0, local_ring=0):
    """Accept per-slot prefixes of one packed block, or a prompt for an individual slot."""
    src = [x for pair in kv for x in pair]
    dst = [x for pair in caches for x in pair]
    if len(src) != 6 or len(dst) != 6:
        raise ValueError("DSpark needs three context K/V pairs")
    slots, capacity = dst[2].shape[0], dst[2].shape[2] - 32
    local_pitch = dst[0].shape[2] if local_ring else capacity + 32
    if local_ring and (local_ring != 1024 or not local_ring+32 <= local_pitch <= capacity+32 or local_pitch % 32):
        raise ValueError("Invalid local draft ring layout")
    batch = control.shape[0]
    _ctrl(control, batch)
    width = anchors.shape[2] // batch
    if ring and (ring != 4096 or capacity < ring or width > ring):
        raise ValueError("Invalid draft ring layout")
    if (not 1 <= batch <= slots <= 16 or
            first_slot < 0 or first_slot + batch > slots or not 1 <= width <= capacity or capacity % 32):
        raise ValueError("Incompatible draft block or slot count")
    sizes = [local_pitch]*2 + [capacity+32]*2 + [local_pitch]*2
    for x, y, length in zip(src, dst, sizes):
        _check(x, (1, 8, batch * width, 128))
        _check(y, (slots, 8, length, 128))
    _check(anchors, (1, 1, batch * width, 2304))
    _check(last, (1, 1, slots, 2304))
    copy_to = [x for pair in prefix for x in pair] if prefix is not None else []
    pitch = 0
    if prefix is not None:
        if len(copy_to) != 6:
            raise ValueError("Prefix cache needs three K/V pairs")
        pitch = copy_to[2].shape[2]
        if not 64 <= pitch < capacity + 32 or pitch % 32:
            raise ValueError("Prefix cache must be shorter than the full cache")
        for x, length in zip(copy_to, sizes):
            _check(x, (slots, 8, min(pitch, length), 128))
    _run("store.cpp", batch * 264, [control, *src, anchors, *dst, last, *copy_to],
         [batch, width, capacity], [control, anchors], 4160, [first_slot], flags=[pitch, ring, local_ring, local_pitch])


def short_view(source, dest, keep):
    """Snapshot one confirmed slot. Both the ring and the regular prefix remain authoritative."""
    src, dst = ([t for layer in group for t in layer] for group in (source, dest))
    if len(src) != 6 or len(dst) != 6:
        raise ValueError("Expected three K/V pairs")
    local, shared, pitch = src[0].shape[2], src[2].shape[2], dst[0].shape[2]
    if not 64 <= pitch <= min(local, shared, 1024) or any(t % 32 for t in (local, shared, pitch)):
        raise ValueError("Incompatible short prediction pitches")
    if not 32 <= keep <= pitch - 32 or keep % 32:
        raise ValueError("Only confirmed whole tiles belong in the short prediction view")
    for x, y, width in zip(src, dst, (local, local, shared, shared, local, local)):
        _check(x, (1, 8, width, 128))
        _check(y, (1, 8, pitch, 128))
    _run("lens.cpp", 96, src + dst, [local, shared, pitch, keep], [src[0]], 128 * keep)


def pack(source, batch, op, masks=None):
    """Operations: 0 starts an eight-row block, 1/2 selects the draft positions, 3/4 unpack regular or grouped attention."""
    if not 1 <= batch <= 16 or op not in (0, 1, 2, 3, 4):
        raise ValueError("Unsupported draft permutation")
    if op == 0:
        _check(masks, (1, 1, 31, 2304))
    else:
        masks = source
    _check(source, (batch, 8 if op == 4 else 24, 32, 128) if op >= 3 else
           (1, 1, batch if not op else batch * 8, 2304))
    rows = batch * (op if op in (1, 2) else 8)
    heads, cols = (24, 128) if op >= 3 else (1, 2304)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape((1, heads, rows, cols)), ttnn.bfloat16,
                                         ttnn.TILE_LAYOUT, source.device(), ttnn.DRAM_MEMORY_CONFIG)
    _run("pack.cpp", heads * (cols // 32) * ((rows + 31) // 32), [source, masks, out], [batch, op],
         [source], 2048 if op >= 3 else 8192)
    return out


def predictions(x, heads, count, folded):
    """Single-slot residual and output projection input for rows 1..count."""
    if not 1 <= count <= 7 or heads.device() != x.device():
        raise ValueError("Predicted rows must be within the same eight-row proposal")
    _check(x, (1,1,8,2304))
    _check(heads, (1,8 if folded else 24,32,128))
    rows = [ttnn.allocate_tensor_on_device(ttnn.Shape((1,1,count,w)), x.dtype, x.layout,
                                           x.device(), ttnn.DRAM_MEMORY_CONFIG) for w in (2304,3072)]
    _run("predictions.cpp", 72+96, [x, heads, *rows], [count,int(folded)], [x], 2560)
    return tuple(rows)


def flatten(source, batch, grouped=False, choices=0):
    """Project attention rows in slot order, or only predicted rows in choice order."""
    if not 1 <= batch <= 16 or choices not in (0, 1, 2):
        raise ValueError("Expected 1..16 slots and zero, one or two choices")
    _check(source, (batch, 8 if grouped else 24, 32, 128))
    rows = batch * (choices or 8)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, rows, 3072)), ttnn.bfloat16,
                                         ttnn.TILE_LAYOUT, source.device(), ttnn.DRAM_MEMORY_CONFIG)
    _run("flatten.cpp", 96 * ((rows + 31) // 32), [source, out], [batch, int(grouped), choices],
         [source], 6144 if choices else 2048)
    return out


def heads(q, k, v, cache, padded, *, grouped=False):
    """Move the eight-row block into 32-row attention tiles, after the private cache."""
    batch, capacity = cache[0].shape[0], cache[0].shape[2] - 32
    if not 1 <= batch <= 16 or capacity < 32 or capacity % 32 or len(cache) != 2:
        raise ValueError("Unsupported DSpark cache")
    _check(q, (1, 24, batch * 8, 128))
    _check(padded, (batch, 8 if grouped else 24, 32, 128))
    for source, dst in zip((k, v), cache):
        _check(source, (1, 8, batch * 8, 128))
        _check(dst, (batch, 8, capacity + 32, 128))
    _run("heads.cpp", batch * 160, [q, k, v, padded, *cache], [batch, capacity], [q], 2048, flags=[int(grouped)])


def split(source):
    """Return head-major projection tiles for packed DSpark KV or QKV."""
    rows, width = source.shape[-2], source.shape[-1]
    if not 1 <= rows <= (4096 if width == 2048 else 128) or width not in (2048, 5120):
        raise ValueError("Expected up to 4096 KV or 128 QKV rows")
    _check(source, (1, 1, rows, width))
    heads = (8, 8) if width == 2048 else (24, 8, 8)
    tiles = (rows + 31) // 32
    outputs = [ttnn.allocate_tensor_on_device(ttnn.Shape((1, count, rows, 128)), ttnn.bfloat16,
                                              ttnn.TILE_LAYOUT, source.device(), ttnn.DRAM_MEMORY_CONFIG)
               for count in heads]
    q = outputs[0] if len(heads) == 3 else source
    _run("split.cpp", tiles * sum(heads) * 4, [source, q, *outputs[-2:]],
         [tiles, sum(heads)], [source], 8 * 2048)
    return tuple(outputs)
