# SPDX-License-Identifier: MIT
"""Device replay of complete, fixed-position chunks in a private prompt slot.

The scratch model owns its own caches. The caller gets one tuple per chunk
(logits and optional draft features), all at disjoint addresses. A single
ordered device copy publishes the completed prefix to its destination.
"""
import os
from copy import copy
from dataclasses import dataclass
import torch
import ttnn

from .kernels.page_swap import swap
from .multi_stream import (StreamBatch, _corruptible_scope, copy_host_to_device,
                           fork_slot, program_count, trace_region)
from .trace_guard import allocations
from .traced_prefill import host_tensor
from .long_context import replay_ring_pages
from .prefill_buckets import lane_shape, replay_counts, shared_replay_plan


class MaskedReplay(tuple):
    """The replay refreshed the sliding write map before issuing the trace."""
    ring_pages_masked = True

    def __new__(cls, outputs, rows):
        value = super().__new__(cls, outputs)
        value.real_rows = rows
        return value


def whole_prompt(model, slots):
    """Opt-in whole-prompt replay has a different chunking order."""
    return (slots == 16 and model.args.prefill_buckets[-1] == model.args.max_seq_len == 4096
            and model.block_size == 64 and os.getenv("INKLING_PACKED_MTP") == "1"
            and os.getenv("INKLING_PADDED_LANE") == "1"
            and os.getenv("INKLING_MTP_PREFILL_TRACES") == "1")


def eligible(model, slots):
    # The private scratch costs one slot of KV. Keep the first release to
    # the prompt size, cache, and native convolution path exercised on P150.
    flags = ("EAGER_TAIL", "LONG_CONV_STATE", "STATIC_CONV_PREFILL",
             "DYNAMIC_CONV_PREFILL", "LONG_FUSED_SDPA", "BAND_PAGED_KV")
    return (slots in (1, 2, 4, 8, 16) and model.long_context and not model.pool_global
            and lane_shape(model.args.prefill_buckets[-1], model.args.max_seq_len, whole=whole_prompt(model, slots)) is not None
            and all(os.getenv("INKLING_" + name) == "1" for name in flags))


@dataclass
class Chunk:
    start: int
    tokens: object
    pages: object
    metadata: object
    outputs: tuple = ()
    trace: object = None


class ImageBuffers:
    """One pair of tile buffers per bucket width on the shared command queue.

    Always replace *both* tensors, including on an ordinary text chunk.
    An earlier request can never leave its image rows in the next replay.
    """
    def __init__(self, device, width, hidden):
        self.width = width
        self.hidden = hidden
        self.neutral = self.host(torch.ones(width, 1), torch.zeros(width, hidden))
        self.device_inputs = copy_host_to_device(self.neutral, mesh_device=device)

    def host(self, keep, filled):
        if tuple(keep.shape) != (self.width, 1) or tuple(filled.shape) != (self.width, self.hidden):
            raise ValueError("Unexpected image buffer shape")
        return [ttnn.from_torch(t.float().contiguous().reshape(1, 1, self.width, -1),
                                dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT) for t in (keep, filled)]

    def inputs(self, image_data, start, count):
        if image_data is None:
            return self.neutral
        from .vision.prompt import chunk_images
        chunk = chunk_images(*image_data, start, count, self.width)
        return self.host(*chunk) if chunk is not None else self.neutral


class PromptLane:
    def __init__(self, model, size, count, *, taps=False, private=True):
        if not model.long_context or model.pool_global or not 1 <= count <= 8:
            raise ValueError("A prompt lane requires private long-context caches")
        if size <= 0 or size % model.block_size or model.args.prefill_bucket(size) != size:
            raise ValueError("Chunk size must fill exactly one aligned prefill bucket")
        self.whole = (private and taps and count == 1 and size == 4096
                      and whole_prompt(model, model.args.max_batch_size))
        if not self.whole and size * count >= min(model.args.max_seq_len, 65536):
            raise ValueError("Leave room to decode within a short private context")
        self.model = fork_slot(model) if private else model
        self.device = model.mesh_device
        self.size = size
        self.taps = taps
        self.padded = (private and os.getenv("INKLING_PADDED_LANE") == "1"
                       and (size <= 1024 or self.whole) and model.local_blocks * model.block_size >= 1024)
        self.signature = None
        self.chunks = []
        self.replays = 0
        self.captures = 0
        self.compiled = False
        self.extended = (self.padded and taps and (size == 512 or self.whole) and model.args.max_seq_len == 4096
                         and model.args.max_batch_size == 16 and model.block_size == 64
                         and model.args.prefill_bucket(128) == 128
                         and os.getenv("INKLING_MTP_PREFILL_TRACES") == "1")
        # A custom small trace budget should retain the original two chunks.
        if self.extended:
            region = trace_region(self.device)
            self.extended = bool(region and region[1] >= (600 << 20))
        self.keep_tail = self.whole and os.getenv("INKLING_MTP_KEEP_TAIL") == "1"
        if self.whole:
            if not self.extended:
                raise ValueError("Whole-prompt replay requires at least 600 MiB of free trace space")
            shapes = [(0, width) for width in model.args.prefill_buckets]
            if self.keep_tail:
                shapes.extend((start, 128) for start in range(512, 4096, 512))
        elif self.extended:
            shapes = [(start, width) for width in (512,128) for start in range(0,4096,512)]
        else:
            shapes = [(i*size, size) for i in range(count)]
        self.carry = self.keep_tail or (
            self.extended and not self.whole and os.getenv("INKLING_MTP_JOIN_TAIL") == "1")
        self.records = {}
        self.image_inputs = {}
        if (self.extended and size == 512 and os.getenv("INKLING_IMAGES") == "1"
                and os.getenv("INKLING_IMAGE_REPLAY") == "1"):
            for width in sorted({w for _, w in shapes}):
                self.image_inputs[width] = ImageBuffers(self.device, width, model.D)
            print("[inkling] shared image replay enabled", flush=True)
        for start, width in shapes:
            first = start // model.block_size
            pages = torch.arange(first, first + width // model.block_size, dtype=torch.int32)
            ids = torch.zeros((1, width), dtype=torch.int32)
            upload = [host_tensor(ids), host_tensor(pages[None, :])]
            tokens, table = copy_host_to_device(upload, mesh_device=self.device)
            metadata = self.model._bind_prompt(table, width, width, start, None, None, None, mask_ring=self.whole)
            if self.extended and (metadata[1] is None or (start and not hasattr(metadata[0], "local_pages"))):
                raise RuntimeError("Missing dynamic tail or sliding pages for shared prompt replay")
            self.chunks.append(Chunk(start, tokens, table, metadata))
            self.records[start,width] = self.chunks[-1]

    def _body(self, chunk):
        from .prompt_features import prompt_features
        taps = prompt_features(self.model) if self.taps else None
        width = chunk.tokens.shape[-1]
        image = self.image_inputs[width].device_inputs if self.image_inputs else None
        scores = self.model.prefill(chunk.tokens, chunk.pages, n_real=width, start=chunk.start,
                                    taps=taps, _bound=chunk.metadata, image=image)
        raw = (scores, *(taps or []))
        if len(raw) != 1 + 4*int(self.taps):
            raise RuntimeError("Missing prompt features")
        if not chunk.outputs:
            chunk.outputs = raw
        else:
            for x, y in zip(raw, chunk.outputs, strict=True):
                if hasattr(self, "_tap_owners") and (tuple(x.shape) != tuple(y.shape)
                        or x.dtype != y.dtype or x.layout != y.layout or x.buffer_address() == y.buffer_address()):
                    raise RuntimeError(f"Unexpected replay result geometry {x.shape} {x.dtype}, expected {y.shape} {y.dtype}")
                ttnn.assign(x, y)

    def _signature(self):
        buffers = allocations(self.device, native=True)
        count = program_count(self.device)
        return None if buffers is None or count is None else (count, buffers)

    def compile(self):
        if self.compiled:
            return
        for _ in range(2):
            for chunk in self.chunks:
                self._body(chunk)
        ttnn.synchronize_device(self.device)
        self.compiled = True

    def release(self):
        self.signature = None
        ttnn.synchronize_device(self.device)
        for chunk in reversed(self.chunks):
            if chunk.trace is not None:
                ttnn.release_trace(self.device, chunk.trace)
                chunk.trace = None

    def prepare(self, requested=None):
        # The runner's startup sweeps create new programs and invalidate
        # previously captured scratch. Capture only the shapes needed now.
        # The final prepare() still warms every shape after MTP is ready.
        if self.signature is not None and self.signature != self._signature():
            self.release()
        requested = self.chunks if requested is None else requested
        missing = [c for c in requested if c.trace is None]
        if not missing:
            return True
        region = trace_region(self.device)
        if not region or region[1] < len(missing) * (32 << 20):
            return False
        self.compile()
        before = self._signature()
        if before is None:
            return False
        try:
            with _corruptible_scope(self.device):
                for c in missing:
                    c.trace = ttnn.begin_trace_capture(self.device, cq_id=0)
                    try:
                        self._body(c)
                    finally:
                        ttnn.end_trace_capture(self.device, c.trace, cq_id=0)
            if before != self._signature():
                raise RuntimeError("Prompt recording changed live device storage or programs")
        except Exception:
            self.release()
            raise
        self.signature = before
        self.captures += 1
        if self.extended:
            print(f"[inkling] shared prompt capture {self.captures}: recorded {len(missing)}, "
                  f"ready {sum(c.trace is not None for c in self.chunks)}", flush=True)
        return True

    @staticmethod
    def _copy(source, target, *, shared=()):
        if target is source:
            return
        pairs = []
        destinations = {}
        for a, b in zip(StreamBatch._state(source), StreamBatch._state(target), strict=True):
            if a is None and b is None:
                continue
            if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError("Incompatible prompt and decode states")
            src, dst = a.buffer_address(), b.buffer_address()
            if src in shared or dst in shared:
                if src != dst:
                    raise ValueError("A global pool buffer was rebound between prompt and decode")
                continue
            if src == dst:
                raise ValueError("Prompt and decode must own separate states")
            if dst in destinations:
                if destinations[dst] != src:
                    raise ValueError("Different prompt states alias one destination")
                continue
            destinations[dst] = src
            pairs.append((a, b))
        swap(pairs, copy_only=True)

    def maybe_run(self, tokens, target, offset=0, *, image_data=None):
        if image_data is not None and (not self.image_inputs or offset):
            return ()
        first = offset // self.size
        if self.extended:
            plan = shared_replay_plan(offset, tokens.numel(), self.model.args.prefill_bucket,
                                      whole=self.whole, carry=self.carry, keep_tail=self.keep_tail)
            counts = tuple(real for _, _, real in plan)
            chunks = [self.records[start, width] for start, width, _ in plan]
        else:
            counts = replay_counts(self.size, len(self.chunks), offset, tokens.numel(),
                                   self.padded, self.model.args.prefill_bucket)
            chunks = self.chunks[first:first + len(counts)]
        n = len(counts)
        if n == 0 or not self.prepare(chunks if self.extended else None):
            return ()
        tokens = tokens.reshape(-1)
        if first:
            # The scheduler may have advanced any other slot since this
            # request's preceding chunk. Restore all live state here.
            self._copy(target, self.model)
        for c, real in zip(chunks, counts, strict=True):
            width = c.tokens.shape[-1]
            local = c.start - offset
            ids = tokens[local:local+real].reshape(1, real)
            if real < width:
                ids = torch.nn.functional.pad(ids, (0, width-real))
            uploads, targets = [host_tensor(ids)], [c.tokens]
            if self.padded:
                # The LM head and convolutions read this device descriptor.
                # Refresh on full chunks too, or the previous short length
                # could leak into a later request on the same physical lane.
                # Descriptor word two is only for nonempty continuations.
                # New requests never inherit the preceding slot's history.
                carry = int(self.carry and c.start > 0 and real < 3)
                info = torch.tensor([[0, real, carry, 0, 0, 0, 0, 0]])
                uploads.append(host_tensor(info, ttnn.uint32))
                targets.append(c.metadata[1].descriptor)
            if self.extended and hasattr(c.metadata[0], "local_pages"):
                # Pad-only writes can erase tokens still in the 1024-row window.
                # Upload on every invocation so a previous tail cannot suppress
                # a real page in a subsequent full chunk.
                pages = replay_ring_pages(c.start, real, width, self.model.block_size, self.model.local_blocks)
                uploads.append(host_tensor(torch.tensor([pages], dtype=torch.int32)))
                targets.append(c.metadata[0].local_pages)
            if self.image_inputs:
                inputs = self.image_inputs[width]
                uploads.extend(inputs.inputs(image_data, local, real))
                targets.extend(inputs.device_inputs)
            copy_host_to_device(uploads, targets)
            ttnn.execute_trace(self.device, c.trace, cq_id=0, blocking=False)
        self._copy(self.model, target)
        target._wide_global_handoff = False
        target._far_mask_handoff = False
        if self.replays < 4:
            print(f"[inkling] prompt lane offset={offset} chunks={n} rows={counts} taps={self.taps} "
                  f"captures={self.captures}", flush=True)
        self.replays += n
        if self.extended:
            return tuple(MaskedReplay(c.outputs, real) for c, real in zip(chunks, counts, strict=True))
        return tuple(c.outputs for c in chunks)


def continuation_starts(chunk, context):
    """Double the available history per checkpoint to bound trace memory."""
    if chunk <= 0:
        raise ValueError("Expected a positive chunk width")
    start = chunk
    while start < context:
        yield start
        start *= 2


def pooled_tables(pages, count, width, zero, block=64, *, start=0):
    """Two views of the same live prefix for cache writes and SDPA reads.

    The writer skips -1 entries. The reader uses a permanent zero page.
    Both lists have fixed device sizes for the recorded bucket. Readers
    see the prefix too. Writers only see pages for the new chunk.
    """
    if (block != 64 or width % block or not 0 < count <= width
            or (width > 4096 and not (start == 0 and width in (4224, 8192) and count > 4096))
            or start < 0 or start % 4096 or (start and start & (start-1))
            or (start > 4096 and width > 512) or start + count > zero * block):
        raise ValueError("Invalid pooled replay geometry")
    first = start // block
    end = first + (count+block-1)//block
    if pages.numel() < end:
        raise ValueError("Incomplete scheduler pages")
    ids = pages.reshape(-1)[:end]
    if (ids.dtype not in (torch.int32, torch.int64) or (ids < 0).any() or (ids >= zero).any()
            or torch.unique(ids).numel() != ids.numel()):
        raise ValueError("Pooled replay requires distinct assigned pages")
    write = torch.full((1, width//block), -1, dtype=torch.int32)
    read = torch.full(((start+width+4095)//4096, 64), zero, dtype=torch.int32)
    write[0, :end-first] = ids[first:]
    read.view(-1)[:end] = ids
    return write, read


class PoolPromptLane(PromptLane):
    """Replay a prompt chunk into scheduler-owned global pages.

    The model fork owns the private sliding history and convolutions. Only
    global KV tensors alias the real slots. Their page IDs are device inputs.
    No capture may write a page that belonged to a previous request.
    """

    def __init__(self, model, *, short_only=False, continuation=False):
        flags = ("EAGER_TAIL", "LONG_CONV_STATE", "STATIC_CONV_PREFILL",
                 "DYNAMIC_CONV_PREFILL", "LONG_FUSED_SDPA", "BAND_PAGED_KV",
                 "MTP_EAGER_TAIL", "MTP_VERIFY_WARM", "MTP_REUSE", "PACKED_MTP")
        widths = model.args.prefill_buckets
        small = short_only and widths[-1] == 2048 and os.getenv("INKLING_POOL_LONG_DRAFT") == "1"
        if (not model.pool_global or not model.long_context or model.block_size != 64
                or model.args.max_batch_size != 16
                or (not small and widths[-1] not in ((4096, 8192) if short_only else (4096,)))
                or any(w % 64 or w > widths[-1] for w in widths)
                or any(os.getenv("INKLING_" + name) != "1" for name in flags)):
            raise ValueError("Pooled replay needs 16 MTP slots and page-aligned chunks with a supported pooled width")
        self.model = fork_slot(model)
        self.initial = model
        self.device = model.mesh_device
        self.taps = self.extended = True
        self.compiled = self.ready = False
        self.signature = None
        self.replays = self.captures = 0
        self.chunks = []
        self.records = {}
        self.image_inputs = {}
        self.zero = model.max_num_blocks
        self.global_buffers = {t.buffer_address() for layer in model.layers if not layer.is_sliding
                               for visit in layer.passes for t in visit.attn.kv_cache}
        self.blank = {}
        # The start is baked into attention, including its relative bias,
        # ring rotation and mask. Never replay one position at another.
        shapes = [(0, w) for w in widths if not short_only or w <= 2048]
        self.continuation = continuation
        if continuation:
            # With 2K chunks, position 4096 follows two complete chunks.
            # The second chunk (start=2048) stays eager. Never reuse the
            # start=4096 trace at a different absolute position.
            if 4096 not in widths and not small:
                raise ValueError("Pooled continuation replay needs a 4096-row bucket")
            ceiling = 2048
            if (short_only and widths[-1] == 8192 and model.args.max_seq_len == 1048576
                    and os.getenv("INKLING_8K_FEW_TAILS") == "1"):
                # The scheduler normally starts at 8K intervals. Keep the
                # 4K + tiny split but avoid reserving rare 4K + medium traces.
                ceiling = 128
            shapes.extend((4096, w) for w in widths
                          if w <= ceiling and 4096 + w <= model.args.max_seq_len)
            if (short_only and widths[-1] == 8192 and model.args.max_seq_len == 262144
                    and os.getenv("INKLING_POOL_TAIL_LEVELS") == "1"):
                # A full first chunk is common with both a small remainder
                # and the 4K scheduler limit while other clients decode.
                if os.getenv("INKLING_POOL_FIRST4K") == "1":
                    shapes.append((0, 4096))
                    if os.getenv("INKLING_POOL_FIRST4224") == "1" and self.zero >= 66:
                        # Keep this one extra bucket private to the initial replay.
                        # Continuations and image requests use the standard schedule.
                        self.model.args = copy(model.args)
                        self.model.args.prefill_buckets = sorted(set(widths) | {4224})
                        shapes.append((0, 4224))
                    if os.getenv("INKLING_POOL_FIRST8K") == "1" and self.zero >= 128:
                        shapes.append((0, 8192))
                # At most ten extra traces. The retained tensors of the
                # initial buckets also serve every later call at that width.
                shapes.extend((start, w) for start in continuation_starts(8192, model.args.max_seq_len)
                              for w in widths if w in (128, 512) and start + w <= self.zero * 64)
        for start, width in shapes:
            tokens = host_tensor(torch.zeros((1, width), dtype=torch.int32))
            null = host_tensor(torch.full((1, width//64), -1, dtype=torch.int32))
            unused = host_tensor(torch.full(((start+width+4095)//4096, 64), self.zero, dtype=torch.int32))
            ids, pages, page_map = copy_host_to_device([tokens, null, unused], mesh_device=self.device)
            bound = self.model._bind_prompt(pages, width, width, start, None, None, page_map, mask_ring=True)
            if (bound[1] is None or not hasattr(bound[0], "local_pages")
                    or bound[0].band_global_pages is not pages):
                raise RuntimeError("Pooled replay needs dynamic tail, ring and global pages")
            c = Chunk(start, ids, pages, bound)
            self.chunks.append(c)
            self.records[start, width] = c
            self.blank[start, width] = [null, unused]
        if (short_only and self.chunks and os.getenv("INKLING_PROMPT_SHARED_RESULT") == "1"
                and max(width for _, width in self.records) <= 2048):
            from .kernels.band_sdpa.native import ink_cut
            from .prompt_workspace import result_rows
            from .prompt_features import DraftFeatures, prompt_features

            dtype = ttnn.bfloat16 if isinstance(prompt_features(model), DraftFeatures) else ttnn.float32
            self._tap_owners, buffers = result_rows(
                self.device, (n for _, n in self.records), model.D, model.V, dtype, ink_cut.draft_prefix_view)
            for (_, n), chunk in self.records.items():
                chunk.outputs = buffers[n]
            print(f"[inkling] pooled replay uses one result across {len(buffers)} widths, taps={dtype}", flush=True)

    def _body(self, chunk):
        # A pooled replay publishes just one chunk per scheduled call. By
        # the next call its logits and taps have been consumed on CQ0. Use
        # one result set per width, even when start changes. This does not
        # apply to private lanes that return several chunks at once.
        if chunk.start and not chunk.outputs:
            chunk.outputs = self.records[0, chunk.tokens.shape[-1]].outputs
            if not chunk.outputs:
                raise RuntimeError("Compile the initial pooled prompt before its continuation")
        super()._body(chunk)

    def compile(self):
        if not self.compiled:
            super().compile()
            # The draft still appends the original 4096 + 128 spans.
            # Prime both tap slices before the first verifier capture.
            first = self.records.get((0, 4224))
            if first is not None:
                for tap in first.outputs[1:]:
                    _ = tap[:, :, :4096, :]
                    _ = tap[:, :, 4096:4224, :]
            # Compile the private history transfer before traces start.
            self._copy(self.model, self.initial, shared=self.global_buffers)
            if any(c.start for c in self.chunks):
                self._copy(self.initial, self.model, shared=self.global_buffers)
            del self.initial
            if (self.continuation and not self.image_inputs and os.getenv("INKLING_WARM_LONG_TAILS") == "1"
                    and os.getenv("INKLING_POOL_LONG_DRAFT") == "1"):
                self._compile_far()

    def _compile_far(self):
        # Warm the aligned and unaligned query schedules on the private
        # model before decoder capture. Full KV reads go to the sink page,
        # all full KV writes are skipped. The page map for every real
        # request is still generated by the normal prefill path.
        widths = sorted(w for base, w in self.records if base == 0 and w <= 2048)
        for start in (2048, 32768, 34816):
            for width in widths:
                if start + width > self.zero * 64:
                    continue
                count = program_count(self.device)
                self._compile_one(start, width)
                stop = program_count(self.device)
                print(f"[inkling] pooled prime start={start} rows={width} programs={count}->{stop}", flush=True)
        ttnn.synchronize_device(self.device)

    def _compile_one(self, start, width):
        # No capture is kept. Reuse an existing neutral input and the
        # output buffers for this width, without adding a scheduler bucket.
        initial = self.records[0, width]
        unused = host_tensor(torch.full(((start+width+4095)//4096, 64), self.zero, dtype=torch.int32))
        page_map = copy_host_to_device([unused], mesh_device=self.device)[0]
        bound = self.model._bind_prompt(initial.pages, width, width, start, None, None, page_map, mask_ring=True)
        if bound[0].band_global_pages is not initial.pages:
            raise RuntimeError("The continuation warm-up lost its masked global writes")
        self._body(Chunk(start, initial.tokens, initial.pages, bound))

    def prepare(self, requested=None):
        if self.signature is not None and self.signature != self._signature():
            self.release()
        if requested is None:
            # The 32 MiB figure is a per-trace reservation. The short
            # prompts use less. If the combined estimate comes up short,
            # capture the required shapes first and then measure the space
            # that remains before deciding whether to drop an optional one.
            optional = {(0, 4224), (0, 8192)}
            pending = {key: c for key, c in self.records.items() if c.trace is None}
            if optional.intersection(pending):
                region = trace_region(self.device)
                normal = [c for key, c in pending.items() if key not in optional]
                if normal and region and len(normal) * (32 << 20) <= region[1] < len(pending) * (32 << 20):
                    if not self._record_neutral(normal):
                        self.ready = False
                        return False
            # Keep the standard shapes usable when the verification programs
            # occupy more trace space than expected. Retain all allocations
            # so a fallback never invalidates an existing decode capture.
            for width in (8192, 4224):
                extra = self.records.get((0, width))
                if extra is None or extra.trace is not None:
                    continue
                region = trace_region(self.device)
                missing = sum(c.trace is None for c in self.records.values())
                if region and region[1] < missing * (32 << 20):
                    del self.records[0, width]
                    print(f"[inkling] Low trace space, omitting optional {width}-row capture", flush=True)
            requested = list(self.records.values())
        self.ready = self._record_neutral(requested)
        return self.ready

    def _record_neutral(self, requested):
        for c in requested:
            if c.trace is None:
                # A recapture may run the previous request's inputs. Never
                # let any of those addresses become live global writes.
                copy_host_to_device(self.blank[c.start, c.tokens.shape[-1]], [c.pages, c.metadata[0].global_page_map])
        if len(requested) > 1 and os.getenv("INKLING_POOL_PROMPT_BUDGET") == "1":
            # Use the measured balance after each capture group. Retain
            # the full 32 MiB worst-case check for every individual trace.
            pending = [chunk for chunk in requested if chunk.trace is None]
            while pending:
                region = trace_region(self.device)
                count = region[1] // (32 << 20) if region else 0
                if count < 1 or not super().prepare(pending[:count]):
                    return False
                pending = pending[count:]
            return True
        return super().prepare(requested)

    def first_chunk(self, tokens, pages, target):
        return self.replay(tokens, pages, target, start=0)

    def replay(self, tokens, pages, target, *, start):
        if not self.ready:
            return ()
        real = tokens.numel()
        width = self.model.args.prefill_bucket(real)
        c = self.records.get((start, width))
        if c is None:
            return ()
        write, read = pooled_tables(pages, real, width, self.zero, start=start)
        if not self.prepare([c]):
            return ()
        if start:
            # Other requests can occupy the trace lane between scheduled
            # chunks. Restore this slot's private history after any capture.
            self._copy(target, self.model, shared=self.global_buffers)
        ids = torch.nn.functional.pad(tokens.reshape(1, real), (0, width-real))
        if (host := getattr(self.model, "host_embed", None)) is not None:
            host.prompt_rows(ids)
        ring = replay_ring_pages(start, real, width, 64, self.model.local_blocks)
        carry = int(start > 0 and real < 3)
        info = torch.tensor([[0, real, carry, 0, 0, 0, 0, 0]])
        meta, tail = c.metadata
        copy_host_to_device(
            [host_tensor(ids), host_tensor(write), host_tensor(read), host_tensor(torch.tensor([ring])),
             host_tensor(info, ttnn.uint32)],
            [c.tokens, c.pages, meta.global_page_map, meta.local_pages, tail.descriptor])
        ttnn.execute_trace(self.device, c.trace, cq_id=0, blocking=False)
        self._copy(self.model, target, shared=self.global_buffers)
        target._wide_global_handoff = target._far_mask_handoff = False
        self.replays += 1
        if self.replays <= 8 or self.replays % 32 == 0:
            print(f"[inkling] pool replay {self.replays} rows={real}/{width} captures={self.captures} "
                  f"start={start}", flush=True)
        return (MaskedReplay(c.outputs, real),)
