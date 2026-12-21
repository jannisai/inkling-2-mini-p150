# SPDX-License-Identifier: MIT
"""DSpark for independent sequences on a compact target.

A single matrix product projects all active rows. Each sequence sees only its own
confirmed cache and the eight non-causal block rows. The prediction head runs
only on rows 1..K, with the Markov recurrence batched across sequences.
"""
import os
from copy import copy
from typing import NamedTuple

import ttnn

from .draft import Draft
from .kernels import draft_batch as db
from .kernels.logit_softcap import greedy_rows


# Stock TTNN 1D multicast on the P150. Values are (output tiles,
# reduction tiles). Keep the automatic schedule for the wider MLP and head.
_PROPOSAL_BLOCKS = {
    (9216, 2304): (2, 12),
    (3072, 2304): (2, 6),
    (2304, 2048): (2, 12),
    (2304, 5120): (3, 4),
    (4608, 768): (1, 36),
}


class PartialOffers(NamedTuple):
    """Buffers shared by two one-request draft traces. Only rows 0..2 are ready."""

    table: "ttnn.Tensor"
    logits: "ttnn.Tensor"
    ctx: "ttnn.Tensor"
    state: "ttnn.Tensor"


class PackedDraft(Draft):
    """Share a ResidentDraft's immutable matrices, with separate per-request contexts."""
    def __init__(self, template, batch):
        if not 1 <= batch <= 16:
            raise ValueError("Packed drafter supports one to sixteen independent contexts")
        self.__dict__.update(vars(template))
        self.batch = batch
        self.record_margin = batch == 1 and os.getenv("INKLING_DRAFT_MARGINS") == "1"
        self.block_gains = {}
        mode = os.getenv("INKLING_DRAFT_ROWS_NORM", "0")
        if mode in ("1", "2"):
            from .kernels.draft_norm import pack_gain
            for key, host in template.norm_gains.items():
                for fmt in ([ttnn.bfloat16] if mode == "1" else [ttnn.bfloat16, ttnn.float32]):
                    self.block_gains[key, fmt] = pack_gain(host, self.device, fmt)
        elif mode != "0":
            raise ValueError("INKLING_DRAFT_ROWS_NORM takes 0, 1 (hidden) or 2 (hidden and taps)")
        self.prompt = template.meta
        k_chunk = int(os.getenv("INKLING_DRAFT_K_CHUNK", "32"))
        compact = os.getenv("INKLING_DRAFT_LOCAL_RING") == "1" and self.capacity > template.meta.window
        if compact and (len(self.layers) != 3 or tuple(self.cfg["local_layer_ids"]) != (0, 2)):
            raise ValueError("Unexpected DSpark local layer order")
        self.meta = db.BatchMetadata(template.meta.table, self.capacity, self.proposals + 1,
                                     batch, template.meta.window, k_chunk,
                                     local_ring=template.meta.window if compact else 0,
                                     angle_page=getattr(template.meta, "angle_page", None))
        if k_chunk != 32:
            self.sdpa = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self.device.compute_with_storage_grid_size(),
                q_chunk_size=32, k_chunk_size=k_chunk, exp_approx_mode=False)
        self.lengths = [0] * batch
        self.rotate_pairs = os.getenv("INKLING_DRAFT_ROTATE") == "1"
        self.last_only = os.getenv("INKLING_DRAFT_LAST") == "1"
        self.flat = self.last_only or os.getenv("INKLING_DRAFT_FLAT") == "1"

        def zeros(*dims):
            return ttnn.zeros(dims, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
        self.last = zeros(1, 1, batch, 2304)
        self.state0 = zeros(1, 1, batch, self.rank)
        self.kv = [tuple(zeros(batch, 8, p, 128) for _ in range(2)) for p in self.meta.pitches()]
        self.prefix_kv = self.prefix_meta = None
        self.prefix_limit = 0
        prefix = int(os.getenv("INKLING_DRAFT_PREFIX", "0"))
        if prefix < 0 or prefix % 32:
            raise ValueError("INKLING_DRAFT_PREFIX must be a nonnegative multiple of 32")
        pitch = (prefix + 32 + k_chunk - 1) // k_chunk * k_chunk
        if prefix and pitch < self.meta.pitch:
            self.prefix_limit = pitch - 32
            self.prefix_meta = self.meta.prefix(pitch)
            # The local layers have the same rolling storage, positions
            # and pitches in both length regimes. Reuse the physical ring.
            share = (os.getenv("INKLING_DRAFT_SHARE_LOCAL") == "1"
                     and os.getenv("INKLING_POOL_PREFIX_ROWS", "0") == "0" and compact)
            self.prefix_kv = [
                self.kv[i] if share and i in self.cfg["local_layer_ids"] and p == self.meta.pitches()[i]
                else tuple(zeros(batch, 8, p, 128) for _ in range(2))
                for i, p in enumerate(self.prefix_meta.pitches())
            ]
        self.fold = os.getenv("INKLING_DRAFT_FOLD", "0")
        if self.fold not in ("0", "sdpa", "decode"):
            raise ValueError("INKLING_DRAFT_FOLD takes 0, sdpa or decode")
        if self.fold == "decode" and batch > 8:
            self.fold = "sdpa"
        self.padded = zeros(batch, 24 if self.fold == "0" else 8, 32, 128)

    def _linear(self, x, w, dtype=ttnn.bfloat16):
        """Use one multicast strip per worker for at most one tile of DSpark rows."""
        setting = os.getenv("INKLING_DRAFT_BLOCKS", "0")
        if setting not in ("1", "order"):
            return super()._linear(x, w, dtype)
        shape = tuple(w.shape)[-2:]
        if (w.dtype == ttnn.bfloat8_b and x.dtype == ttnn.bfloat16
                and tuple(x.shape)[:2] == (1, 1) and 0 < x.shape[-2] <= 32
                and shape in _PROPOSAL_BLOCKS):
            grid = self.device.compute_with_storage_grid_size()
            strip, block = _PROPOSAL_BLOCKS[shape]
            if setting == "order":
                block = 2
            if grid.x * grid.y * strip * 32 >= shape[1]:
                pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(grid.x, grid.y),
                    in0_block_w=block, out_subblock_h=1, out_subblock_w=strip,
                    per_core_M=1, per_core_N=strip, fuse_batch=True, fused_activation=None, mcast_in0=True)
                return ttnn.matmul(x, w, dtype=dtype, compute_kernel_config=self.ck, program_config=pc)
        return super()._linear(x, w, dtype)

    def _norm(self, x, w):
        packed = self.block_gains.get((id(w), x.dtype))
        if packed is not None and x.shape[-2] <= 32 and tuple(x.shape)[:2] == (1, 1):
            from .kernels.draft_norm import apply
            return apply(x, packed, self.cfg["rms_norm_eps"])
        return super()._norm(x, w)

    def _rotate(self, x, angles):
        if self.rotate_pairs:
            from .kernels.draft_rotate import rotate
            return rotate(x, angles)
        return Draft._rotate(x, angles)

    def _append(self, taps, angles, control, first_slot=0):
        if len(taps) != 4:
            raise ValueError("DSpark needs four confirmed features")
        mixed = None
        limit = 4096 if os.getenv("INKLING_DRAFT_PROMPT_IO") in ("mix", "both") else 64
        if (os.getenv("INKLING_DRAFT_MIX") == "1" and taps[0].shape[-2] <= limit
                and taps[0].dtype in (ttnn.float32, ttnn.bfloat16)
                and all(x.dtype == taps[0].dtype and x.memory_config() == ttnn.DRAM_MEMORY_CONFIG
                        for x in taps)):
            from .kernels.draft_mix import weighted
            mixed = weighted(taps, self.alpha)
        else:
            taps = [ttnn.typecast(ttnn.typecast(x, ttnn.bfloat16), ttnn.float32) for x in taps]
        kv = self._project_context(taps, angles, mixed=mixed)
        anchors = self._mix(taps, 3, self.anchor_norm, mixed=mixed)
        db.store(kv, anchors, self.kv, self.last, control, first_slot, prefix=self.prefix_kv,
                 ring=self.meta.ring, local_ring=self.meta.local_ring)

    def prefill(self, index, taps, count, start):
        if not 0 <= index < self.batch or not 0 < count <= taps[0].shape[2]:
            raise ValueError("Invalid draft slot or prompt length")
        if start and self.lengths[index] != start:
            raise ValueError("Non-consecutive draft prompt")
        padded = taps[0].shape[2]
        if self.meta.ring and padded > self.meta.ring:
            from .prefill_buckets import draft_spans
            # Keep every live target row. Only the smaller DSpark ring
            # can discard the oldest part of a full prompt. Slicing on
            # tile boundaries also keeps the projections at warmed sizes.
            for lo, hi, live in draft_spans(count, padded, self.meta.ring):
                self.prompt.submit(start + lo, live, 0, prefill=True)
                self._append([x[:, :, lo:hi, :] for x in taps], self._angles(start + lo, hi - lo),
                             self.prompt.control, index)
        else:
            self.prompt.submit(start, count, 0, prefill=True)
            self._append(taps, self._angles(start, padded), self.prompt.control, index)
        self.lengths[index] = start + count

    def submit(self, keeps, anchors):
        self.meta.submit(list(zip(self.lengths, keeps, anchors, strict=True)))
        self.lengths = [pos+keep for pos, keep in zip(self.lengths, keeps)]

    def _block(self, meta, cache):
        b, n = self.batch, self.batch*8
        host = getattr(self.target, "host_embed", None)
        embedded = self.target._embed(meta.anchor) if host is None else self.target._embed(host.indices(b), host.draft)
        x = db.pack(ttnn.typecast(embedded, ttnn.bfloat16), b, 0, self.mask_rows)
        if self.fold == "decode":
            masks = [ttnn.reshape(ttnn.repeat(m, (1, 8, 1, 1)), (1, b*8, 32, m.shape[-1]))
                     for m in meta.masks]
        else:
            masks = meta.masks
        for i, layer in enumerate(self.layers):
            qkv = self._linear(self._norm(x, layer["input_layernorm"]), layer["qkv"])
            if os.getenv("INKLING_DRAFT_HEAD_TILES") == "1":
                q, k, v = db.split(qkv)
            else:
                q = self._heads(qkv[:, :, :, :3072], 24)
                k = self._heads(qkv[:, :, :, 3072:4096], 8)
                v = self._heads(qkv[:, :, :, 4096:], 8)
            q = self._rotate(self._norm(q, layer["self_attn.q_norm"]), meta.query)
            k = self._rotate(self._norm(k, layer["self_attn.k_norm"]), meta.query)
            db.heads(q, k, v, cache[i], self.padded, grouped=self.fold != "0")
            opts = dict(attn_mask=masks[int(i in self.cfg["local_layer_ids"])], is_causal=False,
                        program_config=self.sdpa, compute_kernel_config=self.ck)
            if self.fold == "decode":
                q = ttnn.reshape(self.padded, (1, b*8, 32, 128))
                kv = [ttnn.reshape(a, (b*8, 1, a.shape[-2], 128)) for a in cache[i]]
                y = ttnn.transformer.scaled_dot_product_attention_decode(q, *kv, **opts)
                y = ttnn.reshape(y, (b, 8, 32, 128))
            else:
                y = ttnn.transformer.scaled_dot_product_attention(self.padded, *cache[i], **opts)
            # Every noncausal attention still consumes all eight rows. The
            # last layer has only per-token operations after attention.
            thin = self.last_only and i == len(self.layers)-1
            if self.flat:
                if thin and b == 1 and os.getenv("INKLING_DRAFT_PREDICTIONS") == "1":
                    x, y = db.predictions(x, y, self.proposals, self.fold != "0")
                elif thin and self.proposals > 2:
                    assert b == 1
                    y = db.flatten(y, b, self.fold != "0")[:, :, 1:1+self.proposals, :]
                    x = x[:, :, 1:1+self.proposals, :]
                else:
                    y = db.flatten(y, b, self.fold != "0", self.proposals if thin else 0)
                    if thin:
                        x = db.pack(x, b, self.proposals)
            else:
                live = db.pack(y, b, 3 if self.fold == "0" else 4)
                y = ttnn.reshape(ttnn.permute(live, (0, 2, 1, 3)), (1, 1, n, 3072))
            x = ttnn.add(x, self._linear(y, layer["out"]))
            gu = self._linear(self._norm(x, layer["post_attention_layernorm"]), layer["gu"])
            if os.getenv("INKLING_DRAFT_SWIGLU") == "1":
                from .kernels.draft_swiglu import swiglu
                act = swiglu(gu, "bf")
            else:
                act = ttnn.mul(ttnn.silu(gu[:, :, :, :9216]), gu[:, :, :, 9216:])
            x = ttnn.add(x, self._linear(act, layer["down"]))
        return self._norm(x if self.last_only else db.pack(x, b, self.proposals), self.final)

    def leading_slots(self, n):
        """Prediction-only view. Confirmed rows still use the full parent's store.

        Packed B,H,T,D caches keep the same strides for a leading group.
        The attention scratch tile is at the end of *each* slot, so the
        suffix never sees a write from this view. Keep the full cache live.
        """
        if self.proposals != 1 or not 1 <= n < self.batch:
            raise ValueError("Draft slot views need one prediction and a proper prefix")
        from .kernels.band_sdpa.native import ink_cut
        def leading(t):
            if (t.shape[0] != self.batch or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                    or t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT):
                raise ValueError("Expected whole leading batches of a BF16 draft tensor")
            view = ink_cut.draft_prefix_view(t, n)
            if view.buffer_address() != t.buffer_address():
                raise ValueError("Expected a shared draft allocation")
            return view
        def cache_view(cache):
            return [tuple(leading(t) for t in layer) for layer in cache]
        child = copy(self)
        child.batch = n
        child.kv = cache_view(self.kv)
        child.padded = leading(self.padded)
        child.state0 = self.state0[:, :, :n, :]
        child.meta = copy(self.meta)
        child.meta.masks = tuple(leading(m) for m in self.meta.masks)
        if self.prefix_limit:
            child.prefix_kv = cache_view(self.prefix_kv)
            child.prefix_meta = copy(self.prefix_meta)
            child.prefix_meta.masks = tuple(leading(m) for m in self.prefix_meta.masks)
        return child

    def step(self, taps, *, prefix=False, leading=None):
        meta, cache = (self.prefix_meta, self.prefix_kv) if prefix else (self.meta, self.kv)
        meta.prepare()
        self._append(taps, meta.context, meta.control)
        if leading is not None:
            # The anchor, query angles and last accepted activations change
            # every step. These three small slices belong inside the trace.
            n = leading.batch
            short = copy(leading)
            short.last = self.last[:, :, :n, :]
            params = copy(leading.prefix_meta if prefix else leading.meta)
            params.query = tuple(x[:, :, :8*n, :] for x in meta.query)
            params.anchor = meta.anchor[:, :n]
            return short._predict(params, leading.prefix_kv if prefix else leading.kv)
        return self._predict(meta, cache)

    def _predict(self, meta, cache, *, join=False, staged=False):
        b = self.batch
        h = self._block(meta, cache)
        logits = self._proposal_logits(h)
        last = self.last if self.proposals == 1 else ttnn.concat([self.last]*self.proposals, dim=2)
        ctx = ttnn.add(self._linear(ttnn.concat([h, last], dim=3), self.context_w, ttnn.float32), self.rnn_bias)
        gather = (b == 1 and (join or isinstance(self, PackedOne)) and self.rank == 256
                  and self.record_margin and 2 <= self.proposals <= 32
                  and os.getenv("INKLING_DRAFT_JOIN") == "1" and os.getenv("INKLING_DRAFT_CORRECTION") == "1")
        table = (ttnn.allocate_tensor_on_device(ttnn.Shape([self.proposals,16]),ttnn.uint32,
                 ttnn.ROW_MAJOR_LAYOUT,self.device,ttnn.DRAM_MEMORY_CONFIG) if gather else None)
        if staged and not (gather and self.proposals == 7):
            raise ValueError("Staged prediction needs seven joined single-slot rows")
        stop = 3 if staged else self.proposals
        return self._corrections(logits, ctx, self.state0, table, 0, stop, meta.anchor)

    def finish_proposals(self, partial):
        """Resume the recurrent head. The attention cache was updated by the first trace."""
        work = copy(self)
        work.proposals = 7
        return work._corrections(partial.logits, partial.ctx, partial.state, partial.table, 3, 7, None)

    def _corrections(self, logits, ctx, state, table, first, stop, prev):
        b, gather = self.batch, table is not None
        ids = []
        for j in range(first, stop):
            if gather:
                markov = db.markov_row(state, table if j else prev, self.words, max(0,j-1))
            else:
                emb = ttnn.embedding(prev, self.words)
                emb = ttnn.reshape(ttnn.to_layout(emb, ttnn.TILE_LAYOUT), (1, 1, b, self.rank))
                markov = ttnn.concat([state, emb], dim=3)
            recurrent = self._linear(markov, self.next_w, ttnn.float32)
            terminal = j+1 == self.proposals and os.getenv("INKLING_DRAFT_TERMINAL") == "1"
            if (b == 1 and self.rank == 256 and self.proposals <= 32
                    and os.getenv("INKLING_DRAFT_STATE") == "1"):
                from .kernels.draft_state import step as update
                latent, state = update(recurrent, ctx, state, j, terminal=terminal)
            else:
                raw = ttnn.typecast(ttnn.add(recurrent, ctx[:, :, j*b:(j+1)*b, :]), ttnn.bfloat16)
                # The correction uses latent directly. Only another proposal
                # in this block can consume the Markov state. Each block starts
                # again at state0, regardless of acceptance of this one.
                if not terminal:
                    gate = ttnn.sigmoid(raw[:, :, :, :self.rank])
                    candidate = ttnn.tanh(raw[:, :, :, self.rank:2*self.rank])
                    state = ttnn.add(ttnn.mul(gate, state), ttnn.mul(ttnn.rsub(gate, 1.), candidate))
                latent = ttnn.tanh(raw[:, :, :, 2*self.rank:])
            proj = self._linear(latent, self.corr_w, ttnn.float32)
            if b == 1 and self.proposals <= 32 and os.getenv("INKLING_DRAFT_CORRECTION") == "1":
                result = greedy_rows(logits, self.cap, token_map=self.token_map, margin=self.record_margin,
                                     correction=(proj, self.corr_bias, j*b), offer=(table,j) if gather else None)
            else:
                corr = ttnn.typecast(ttnn.add(proj,self.corr_bias),ttnn.bfloat16)
                result = greedy_rows(ttnn.add(logits[:, :, j*b:(j+1)*b, :], corr), self.cap,
                                     token_map=self.token_map, margin=self.record_margin)
            ids.append(result)
            if not gather and j + 1 != self.proposals:
                prev = ttnn.reshape(result[:, :1], (1, b))
        if stop < self.proposals:
            return PartialOffers(table, logits, ctx, state)
        return table if gather else ids


class PackedOne(PackedDraft):
    """Use the same eight-row proposal path with the one-request verifier."""
    def __init__(self, template):
        super().__init__(template, 1)
        self.length = 0

    def reset(self):
        self.length = self.lengths[0] = 0

    def prefill(self, taps, count, start):
        self.lengths[0] = self.length
        super().prefill(0, taps, count, start)
        self.length = self.lengths[0]

    def step(self, taps, *, prefix=False):
        result = super().step(taps, prefix=prefix)
        return result if self.record_margin else [token[:, :1] for token in result]
