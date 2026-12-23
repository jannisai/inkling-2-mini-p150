# SPDX-License-Identifier: MIT
"""Inkling-2-Mini text model on TT's fused kernels (prefill + decode with paged KV caches).

    h = RMSNorm_w(embedding(ids))
    block_states = []                                   # stack of boundary-layer inputs (idx % n_blocks == 0)
    pre-loop layers; loop layers pass 1 (no messages);
    passes 2..P restart from the pre-loop (h, stack); messages = BAR(query[l], stack_pushed_by_previous_pass,
                 previous final h) per loop layer -> MessageGate mixing into q/k/v/mlp inputs (HF semantics);
    post-loop layers; h = final_input(stack, h); h = norm(h); logits = softcap30(h @ lm_head)
Per (layer, pass): own paged K/V cache and short-conv states. Decode is fully on device (trace-capturable):
the only per-step inputs are the token, the position and the page table."""
import torch
import ttnn
from .layer import InklingDecoderLayer
from .block_attention import BlockAttentionResidual
from .attention.operations import RMSNorm, matmul_ck
from .attention import HeadMajorKV
from .masks import make_rel_tables, make_attention_mask
from . import block_attention as _ba
from . import trace_handoff
from . import seqstate
import os
_DEBUG_INPUTS = os.environ.get("INKLING_DEBUG_INPUTS", "0") == "1"


class InklingModel:
    def __init__(self, args, mesh_device, state_dict, tensor_cache_path=None, layer_loader=None):
        """state_dict: HF-named text-model tensors, experts already dequantized to bf16:
            embed_tokens.weight [V,D], embed_tokens.embed_norm.weight, layers.{L}.*, message_input.query [n_loop,4,D],
            final_input.query [D], norm.weight [D], lm_head.weight [V,D].
        layer_loader: optional callable L -> {HF names relative to the layer}: streaming construction from the
        checkpoint through weights.InklingCheckpoint (the host never holds all 24 dequantized layers at once)."""
        self.args = args
        self.long_context = os.getenv("INKLING_LONG_CONTEXT") == "1"
        self.pool_global = self.long_context and os.getenv("INKLING_POOL_GLOBAL_KV") == "1"
        self._private_decode_pages = None
        self._wide_global_requested = os.getenv("INKLING_LONG_DECODE_GEOMETRY") == "1"
        self._wide_global_handoff = False
        self._far_mask_requested = os.getenv("INKLING_SKIP_FAR_ZERO_MASK") == "1"
        self._far_mask_handoff = False
        if (self._wide_global_requested or self._far_mask_requested) and (not self.long_context or args.max_batch_size != 1
                or os.getenv("INKLING_LONG_PRECISION") != "compact"
                or os.getenv("INKLING_LONG_TRACE_EXPERIMENT", "eager") not in ("eager", "request")):
            raise ValueError("Long global decode optimizations require a compact single slot and eager or request-scoped decode")
        self.mesh_device = mesh_device
        cfg = args.text_config
        D, V = args.hidden_size, args.vocab_size
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.ck = matmul_ck()
        self.host_embed = None
        if os.getenv("INKLING_HOST_EMBED") == "1":
            from .staged_embedding import HostEmbedding
            self.host_embed = HostEmbedding(mesh_device, state_dict["embed_tokens.weight"], pooled=self.pool_global,
                                            packed=os.getenv("INKLING_PACKED_MTP") == "1" and os.getenv("INKLING_DRAFT_PACKED") == "1",
                                            images=os.getenv("INKLING_IMAGES") == "1", chunk=int(os.getenv("INKLING_LONG_CHUNK_ROWS", "0")),
                                            buckets=args.prefill_buckets)
            self.embed_weight = self.host_embed.verify
        else:
            self.embed_weight = ttnn.as_tensor(state_dict["embed_tokens.weight"], device=mesh_device, dtype=ttnn.bfloat16,
                                               layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        self.embed_norm = RMSNorm(mesh_device, state_dict["embed_tokens.embed_norm.weight"], cfg.rms_norm_eps, exact=True)
        self.norm = RMSNorm(mesh_device, state_dict["norm.weight"], cfg.rms_norm_eps, exact=True)   # feeds the bf16 head: exact
        self.layers = []
        for L in range(args.n_layers):
            if layer_loader is not None:
                ld = layer_loader(L)
            else:
                ld = {k[len(f"layers.{L}."):]: v for k, v in state_dict.items() if k.startswith(f"layers.{L}.")}
            self.layers.append(InklingDecoderLayer(mesh_device, ld, args, L, tensor_cache_path))
            print(f"   [model] layer {L} built{' (loop)' if args.loop_start <= L < args.loop_end else ''}", flush=True)
        mq = state_dict["message_input.query"]
        self.message_input = [BlockAttentionResidual(mesh_device, mq[l].float(), 4) for l in range(args.loop_end - args.loop_start)]
        self.decode_message_bundle = None
        if os.getenv("INKLING_DECODE_MESSAGE_BUNDLE") == "1" and 4 < mq.shape[0] * 4 <= 64:
            self.decode_message_bundle = BlockAttentionResidual(mesh_device, mq.float().reshape(-1,D), mq.numel()//D)
        self.final_input = BlockAttentionResidual(mesh_device, state_dict["final_input.query"].float(), 1)
        if os.getenv("INKLING_DEPTH_TABLE") in ("prepare", "long", "1"):
            visits = [b for layer in self.layers for b in (layer.attention_input,layer.mlp_input)]
            _ba.prefill_depth.build_panels([*visits,self.final_input],mesh_device)
            _ba.prefill_depth.build_panels(self.message_input,mesh_device)
        lm = state_dict["lm_head.weight"]
        head_formats = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}
        head_format = os.getenv("INKLING_HEAD_WEIGHT_FORMAT", "bf16")
        if head_format not in head_formats:
            raise ValueError(f"Unknown LM head weight format {head_format!r}")
        self.vocab_strips = None
        if os.getenv("INKLING_STREAM_VOCAB") == "1":
            from .kernels.vocabulary import pack
            if head_format != "bfp8":
                raise ValueError("The vocabulary stream requires the BFP8 LM head")
            self.vocab_strips = pack(mesh_device, lm)
            self.lm_head = None
        else:
            self.lm_head = ttnn.as_tensor(lm.T.contiguous().reshape(1, 1, D, V), device=mesh_device,
                                          dtype=head_formats[head_format], layout=ttnn.TILE_LAYOUT, memory_config=dram)
        self.softcap = cfg.final_logit_softcapping
        self.vocab_order = None
        self.sample_lookup = None
        raw_target = os.getenv("INKLING_SAMPLE_RAW", "")
        def note_target(values):
            from .target_words import Lookup
            self.sample_lookup = Lookup(values.float().numpy(), V)
        if self.vocab_strips is not None and os.getenv("INKLING_VOCAB_WINNER") == "1":
            from .kernels.vocab_layout import MixedHead
            from .kernels.vocab_order import device_order

            if not isinstance(self.vocab_strips, MixedHead):
                self.vocab_order = device_order(mesh_device, self.softcap, note_target if raw_target else None)
                if self.vocab_order is None:
                    print("[vocabulary] keeping the separate softcap for this score order", flush=True)
        self.D = D
        self.V = V
        if raw_target and (self.sample_lookup is None or self.vocab_order is None):
            raise ValueError("The chosen sample mode requires a calibrated full BFP8 head")
        self._prefill_ctx = {}

    @classmethod
    def from_checkpoint(cls, args, mesh_device, model_dir, keymap_json=None, tensor_cache_path=None):
        """Build from the original NVFP4 checkpoint through the self-contained torch loader (bit-exact with HF).
        Layers are dequantized and built one at a time to bound host memory."""
        from .weights import InklingCheckpoint
        from .bfp4_pack import active_pack
        ck = InklingCheckpoint(model_dir, keymap_json, unpadded_vocab_size=args.vocab_size)
        shared = ck.shared_state_dict()
        holder = {}
        pack = active_pack()

        def loader(L):
            if L not in holder:
                for lL, sd in ck.iter_layer_state_dicts([L], include_experts=pack is None):
                    holder[lL] = {k[len(f"layers.{lL}."):]: v for k, v in sd.items()}
                    if pack is not None:
                        holder[lL]["mlp._bfp4_layer"] = (pack, lL)
            return holder.pop(L)
        model = cls(args, mesh_device, shared, tensor_cache_path, layer_loader=loader)
        if pack is not None:
            pack.complete()
        return model

    # ---- caches ------------------------------------------------------------------------------------
    def allocate_kv_cache(self, block_size=None, max_num_blocks=None):
        """Paged K/V caches for every (layer, pass): [max_num_blocks, nkv, block_size, hd] bf16."""
        args = self.args
        block_size = block_size or args.block_size
        max_num_blocks = max_num_blocks or args.max_num_blocks
        self.block_size, self.max_num_blocks = block_size, max_num_blocks
        self._bind_kv_caches()
        self._private_decode_pages = None
        if self.long_context and not self.pool_global and os.getenv("INKLING_REUSE_DECODE_MAP") == "1":
            # Each private cache uses logical page i as physical page i for its entire lifetime.
            # Forked slots may share this read-only table while their K/V storage stays private.
            pages = torch.arange(max_num_blocks, dtype=torch.int32).reshape(1, -1)
            self._private_decode_pages = ttnn.from_torch(
                pages, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh_device)
        if self.long_context and os.getenv("INKLING_EXPERT_WORKSPACE") == "1":
            chunk=min(args.max_seq_len,int(os.getenv("INKLING_LONG_CHUNK_ROWS","512")))
            upper=(chunk*8+128*31)//32
            groups=(upper+127)//128*128
            scratch=ttnn.allocate_tensor_on_device((groups*32,self.D),ttnn.bfloat16,
                    ttnn.TILE_LAYOUT,self.mesh_device,ttnn.DRAM_MEMORY_CONFIG)
            for layer in self.layers:
                layer.mlp.weights.prefill_workspace=scratch

    def _prefill_sink_tiles(self):
        """The zero K and V tiles of the sink that the banded prefill attention puts in front of a sliding chunk's
        keys (tt/kernels/band_sdpa), one per tile height it uses (32 and 128) and per head shape, all made here,
        before any decode trace exists. Made lazily by a prefill they were a buffer that stays allocated after the
        chunk, where a live decode trace may write on its next replay (round 12, the trace allocation tracker).
        Kept across rebinds, so a later rebind allocates nothing."""
        tiles = getattr(self, "_sink_tiles", None)
        if tiles is None:
            tiles = self._sink_tiles = {}
        for layer in self.layers:
            cfg = layer.attn.config
            for height in (32, 128):
                shape = (1, cfg.num_kv_heads, height, cfg.head_dim)
                if shape not in tiles:
                    tiles[shape] = ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                              device=self.mesh_device)
        return tiles

    def allocate_private_slot_cache(self):
        """Bind per-slot sliding K/V and either private or pooled global K/V after forking the layers."""
        if not self.long_context:
            raise ValueError("Private slot caches require the long-context model")
        self._bind_kv_caches(self.kv_caches if self.pool_global else None)

    def _bind_kv_caches(self, shared_pool=None):
        args = self.args
        block_size, max_num_blocks = self.block_size, self.max_num_blocks
        self.kv_caches = []
        sink_tiles = self._prefill_sink_tiles()
        from .global_precision import chosen_blocks

        restore = chosen_blocks(
            (i, j) for i, layer in enumerate(self.layers) if not layer.is_sliding
            for j in range(len(layer.passes))
        )
        if restore and (not self.long_context or not self.pool_global):
            raise ValueError("Selected precision needs pooled long context")
        for layer_index, layer in enumerate(self.layers):
            KV, hd = layer.attn.config.num_kv_heads, layer.attn.config.head_dim
            per_layer = []
            for pass_index, P in enumerate(layer.passes):
                P.attn.prefill_sink_tiles = sink_tiles
                blocks = max_num_blocks
                if self.long_context and layer.is_sliding:
                    window = P.attn.config.sliding_window
                    if os.getenv("INKLING_WINDOW_RING") == "1":
                        blocks = min(blocks, (window + block_size - 1) // block_size + 1)
                    else:
                        blocks = min(blocks, max(2048, window + block_size - 1) // block_size + 1)
                    self.local_blocks = blocks
                if shared_pool is not None and not layer.is_sliding:
                    shared = shared_pool[layer_index][pass_index]
                    P.attn.bind_paged_cache(shared, block_size, blocks, args.max_num_blocks)
                    per_layer.append(shared)
                    continue
                paged_band = self.long_context and not layer.is_sliding and os.getenv("INKLING_BAND_PAGED_KV") == "1"
                # Preserve the zero page after the pool. Rollback-only slots
                # cannot write it or any scheduler-owned page during verification.
                dummy = (args.max_batch_size if paged_band and self.pool_global
                         and os.getenv("INKLING_PACKED_MTP") == "1" else 0)
                shape = (blocks + int(paged_band) + dummy, KV, block_size, hd)
                k_dtype = v_dtype = layer.attn.config.cache_dtype
                if self.long_context and not layer.is_sliding:
                    k_dtype, v_dtype = args.global_k_dtype, args.global_v_dtype
                    if (layer_index, pass_index, "k") in restore:
                        k_dtype = ttnn.bfloat8_b
                    if (layer_index, pass_index, "v") in restore:
                        v_dtype = ttnn.bfloat8_b
                elif self.long_context and layer.is_sliding and os.getenv("INKLING_SLIDING_BFP8") == "1":
                    # Private window only. Prefill casts each page to the
                    # cache type and cached_heads expands previous chunks.
                    k_dtype = v_dtype = ttnn.bfloat8_b
                zeros = torch.zeros(shape, dtype=torch.bfloat16)
                def make_cache(values, dtype):
                    return ttnn.as_tensor(values, device=self.mesh_device, dtype=dtype,
                                          layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                k, v = make_cache(zeros, k_dtype), make_cache(zeros, v_dtype)
                del zeros
                shared_pages = (self.pool_global and not layer.is_sliding) or (args.max_batch_size > 1 and not self.long_context)
                sequence_blocks = args.max_num_blocks if shared_pages else None
                P.attn.bind_paged_cache((k, v), block_size, blocks, sequence_blocks)
                per_layer.append((k, v))
            self.kv_caches.append(per_layer)

    def clear_kv_caches(self):
        """Zero every cache with a real write (x*0 keeps NaN/inf; only called between requests, never inside a trace)."""
        for per_layer in self.kv_caches:
            for (k, v) in per_layer:
                ttnn.assign(ttnn.zeros(k.shape, dtype=k.dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh_device), k)
                ttnn.assign(ttnn.zeros(v.shape, dtype=v.dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh_device), v)

    def _prefill_context(self, S):
        """Static per length S (created on the first prefill of that length, i.e. during the eager warmup for the
        warmed buckets): rel tables (e_idx, valid) shared by all layers and the additive mask per layer type."""
        if S not in self._prefill_ctx:
            assert S in getattr(self.args, "prefill_buckets", [S]), \
                f"prefill length {S} is not a warmed bucket: its context would be allocated behind the live decode trace"
            cfg = self.args.text_config
            # The band kernel derives visibility and relative distance from
            # position. Check every consumer before omitting dense tables.
            if (self.long_context and self.pool_global and 512 <= S <= 2048
                    and os.getenv("INKLING_OMIT_BAND_TABLES") == "1"
                    and os.getenv("INKLING_INITIAL_BAND") == "1"
                    and os.getenv("INKLING_LONG_FUSED_SDPA") == "1"
                    and os.getenv("INKLING_BAND_PAGED_KV") == "1"
                    and all(v.attn._qb is not None for layer in self.layers for v in layer.passes)):
                self._prefill_ctx[S] = {True: (None, None), False: (None, None)}
                return self._prefill_ctx[S]
            if S > 2048 and self.long_context and os.getenv("INKLING_WIDE_PREFILL") == "1":
                if os.getenv("INKLING_LOCAL_ATTENTION") != "1":
                    raise ValueError("Wide chunks require native sliding attention")
                self._prefill_ctx[S] = {True:(None,None),False:(None,None)}
                return self._prefill_ctx[S]
            dev = lambda t: ttnn.from_torch(t, device=self.mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                            memory_config=ttnn.DRAM_MEMORY_CONFIG)
            rel = tuple(dev(t) for t in make_rel_tables(S, cfg.rel_extent))
            self._prefill_ctx[S] = {
                True: (rel, dev(make_attention_mask(S, cfg.sliding_window_size))),
                False: (rel, dev(make_attention_mask(S, None))),
            }
        return self._prefill_ctx[S]

    # ---- shared body -------------------------------------------------------------------------------
    def _embed(self, tokens_tt, table=None):
        """tokens_tt: uint32 (or int32) [1,S] (prefill) / [1,1] (decode) on device -> h [1,1,S,D] f32 (RMS-normed)."""
        if tokens_tt.dtype != ttnn.uint32:
            tokens_tt = ttnn.typecast(tokens_tt, ttnn.uint32)           # ttnn.embedding takes UINT32 ids
        x = ttnn.embedding(tokens_tt, self.embed_weight if table is None else table)  # [1,S,D] bf16 ROW_MAJOR
        x = ttnn.to_layout(x, ttnn.TILE_LAYOUT)                           # the elementwise/reduce ops assume TILE
        x = ttnn.reshape(x, (1, 1, x.shape[-2], self.D))
        return self.embed_norm(ttnn.typecast(x, ttnn.float32))

    def _image_embedding(self, hidden, image, size):
        """Splice the host tower output after token normalization and before the first layer."""
        keep, filled = image
        if isinstance(keep, ttnn.Tensor):
            # Fixed device inputs owned by the shared prompt trace.
            if (not isinstance(filled, ttnn.Tensor) or tuple(keep.shape) != (1, 1, size, 1)
                    or tuple(filled.shape) != (1, 1, size, self.D)):
                raise ValueError("Wrong traced image input shape")
            return ttnn.add(ttnn.multiply(hidden, keep), filled)
        if tuple(keep.shape) != (size, 1) or tuple(filled.shape) != (size, self.D):
            raise ValueError(f"Wrong image splice shape for a {size} row prefill")

        def upload(tensor):
            return ttnn.from_torch(tensor.float().contiguous().reshape(1, 1, size, -1), device=self.mesh_device,
                                   dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        return ttnn.add(ttnn.multiply(hidden, upload(keep)), upload(filled))

    def _body(self, h, decode_ctx, page_table, S, n_real=None, *, taps=None):
        visits = self.layer_visits(h, decode_ctx, page_table, S, n_real, taps=taps)
        return self._drive_visits(visits)

    def _drive_visits(self, visits):
        result = None
        while True:
            try:
                item = visits.send(result)
            except StopIteration as done:
                return done.value
            if isinstance(item, _ba.BundleRequest):          # INKLING_GROUP_MESSAGE_BUNDLE: a loop pass's messages
                result = item.rows()
                continue
            layer, h, bank, p, ctx, messages = item
            result = layer.forward(h, bank, p, decode_ctx=ctx, messages=messages, follow=getattr(self, "follow", None))

    def layer_visits(self, h, decode_ctx, page_table, S, n_real=None, *, taps=None, unit_rows=True, defer_output=False):
        """Runs all layers. decode_ctx None -> prefill (fills caches). Returns the final normed hidden [1,1,S,D] f32.
        unit_rows=False: no unit rows for the messages (INKLING_ROW_TAIL_UNIT), for callers that share launches
        between several streams and keep their earlier programs."""
        args = self.args
        D = self.D
        block_states = None
        if decode_ctx is not None and D == 2304 and os.getenv("INKLING_DECODE_ROWS") == "1":
            block_states = _ba.DecodeRows()
        if decode_ctx is None and S > 1 and D == 2304 and _ba.prefill_depth.stock_mix_enabled():
            block_states = _ba.prefill_depth.PrefillBlockBank()
        visit_index = 0
        def run(L, p, messages=None, follow=None):
            """follow: (layer index, has messages) of the next visit when it starts from this visit's output and
            residual states; None at the end of a loop pass that another pass follows, and after the last layer."""
            nonlocal h, block_states, visit_index
            if taps is not None and visit_index in (5, 23, 41):
                taps.append(h)
            visit_index += 1
            layer = self.layers[L]
            if decode_ctx is not None:
                ctx = decode_ctx[0 if layer.is_sliding else 1] if self.long_context else decode_ctx
                self.follow = None if follow is None else (self.layers[follow[0]], follow[1])   # read by _body
                out, new_bs, _ = yield (layer, h, block_states, p, ctx, messages)
            else:
                onehot, mask = self._prefill_context(S)[layer.is_sliding]
                inspect_visit = trace_handoff.SYNC_LAYER == L and p == 0 and getattr(n_real, "start", 0) == 512
                if inspect_visit:
                    trace_handoff.fence(self.mesh_device, L, "before_forward")
                out, new_bs, kv = layer.forward(h, block_states, p, prefill_ctx=(onehot, mask), messages=messages,
                                                n_real=n_real, cache_heads_first=os.getenv("INKLING_FLAT_KV") == "1")
                if inspect_visit:
                    trace_handoff.fence(self.mesh_device, L, "after_forward")
                if kv is not None:
                    k, v = kv
                    kc, vc = self.kv_caches[L][p]
                    if isinstance(kv, HeadMajorKV):
                        kd, vd = ttnn.unsqueeze(k,0), ttnn.unsqueeze(v,0)
                    else:
                        kd = ttnn.permute(ttnn.unsqueeze(k,0),(0,2,1,3))
                        vd = ttnn.permute(ttnn.unsqueeze(v,0),(0,2,1,3))
                    # Initialize the entire final physical page. In particular a 32-row bucket on a
                    # 64-row recycled page otherwise leaves half the KV tile rows from its previous user.
                    # Whole pad-only pages still carry the caller's -1 skip sentinel.
                    tail = (-S) % self.block_size
                    if tail:
                        padding = [(0, 0), (0, 0), (0, tail), (0, 0)]
                        kd = ttnn.pad(kd, padding, 0.0)
                        vd = ttnn.pad(vd, padding, 0.0)
                    write_pages = page_table
                    stored = False
                    if layer.is_sliding and hasattr(n_real, "local_pages"):
                        write_pages = n_real.local_pages
                        if hasattr(n_real, "local_slice"):
                            if os.getenv("INKLING_RING_STORE") == "1":
                                from .kernels.kv_window import store
                                stored = store(kd, vd, kc, vc, getattr(n_real, "start", 0), n_real.local_slice)
                            if not stored:
                                first, stop = n_real.local_slice
                                kd,vd = kd[:,:,first:stop,:],vd[:,:,first:stop,:]
                    if not stored:
                        ttnn.experimental.paged_fill_cache(kc, ttnn.typecast(kd, kc.dtype), write_pages, batch_idx=0)
                        ttnn.experimental.paged_fill_cache(vc, ttnn.typecast(vd, vc.dtype), write_pages, batch_idx=0)
                if inspect_visit:
                    trace_handoff.fence(self.mesh_device, L, "after_cache_write")
            h = out
            if new_bs is not None:
                block_states = new_bs
        last_pass = args.num_passes - 1
        def after(L, p):                                            # the visit behind (L, p), see run
            if L + 1 < args.loop_end and L >= args.loop_start:
                return (L + 1, p > 0)
            if L + 1 == args.loop_end and p < last_pass:
                return None                                         # the next pass restarts from the loop's entry
            return (L + 1, False) if L + 1 < args.n_layers else None
        for L in range(0, args.loop_start):
            yield from run(L, 0, follow=after(L, 0))
        # The [K,1,S,D] stack exists only in prefill (layer.py / block_attention.py key it on S > 1); the original decode path
        # carries [1,1,1,K*D]. Keying these two helpers on the env switch alone made a kd-mode DECODE count one stack
        # entry (shape[0] == 1) and therefore run every loop pass without previous block states.
        kd_layout = _ba._BS_KD and decode_ctx is None and S > 1
        def n_blocks(bs):                                           # entries in the block-state stack
            if isinstance(bs, (_ba.DecodeRows, _ba.prefill_depth.PrefillBlockBank)):
                return bs.count
            return 0 if bs is None else (bs.shape[0] if kd_layout else bs.shape[-1] // D)
        pre_h, pre_bs = h, block_states
        n_pre = n_blocks(block_states)
        for L in range(args.loop_start, args.loop_end):
            yield from run(L, 0, follow=after(L, 0))
        recycle_from = 4096 if os.getenv("INKLING_TRIM_PROMPT_ROWS") == "1" else 8192
        recycle = (decode_ctx is None and S >= recycle_from and isinstance(block_states, _ba.prefill_depth.PrefillBlockBank)
                   and os.getenv("INKLING_PROMPT_RECYCLE") == "1")
        for p in range(1, args.num_passes):
            # HF: previous_block_states = block_states[..., num_pre_loop_blocks + 1:, :] -- the entries pushed by the
            # previous pass AFTER its first one (the first is the loop's entry state, identical in every pass).
            # Both layouts must take entries [n_pre+1, K). The kd branch used to take [0, n_pre+1) (the pre-loop entry
            # plus the pass's first push), i.e. the complement: messages were built from the wrong block states, which
            # is a semantic error outside the BAR itself (so every BAR call still verified against torch).
            prev_bs = None
            if isinstance(block_states, (_ba.DecodeRows, _ba.prefill_depth.PrefillBlockBank)):
                prev_bs = block_states.previous_pass(n_pre)
            elif n_blocks(block_states) > n_pre + 1:
                prev_bs = (ttnn.slice(block_states, [n_pre + 1, 0, 0, 0], [n_blocks(block_states), 1, S, D]) if kd_layout else
                           ttnn.slice(block_states, [0, 0, 0, (n_pre + 1) * D], [1, 1, S, block_states.shape[-1]]))
            prev_h = h
            h, block_states = pre_h, pre_bs
            if recycle and p == last_pass and os.getenv("INKLING_TRIM_PROMPT_ROWS") == "1":
                # No further pass restarts here. The first visit has its
                # own reference until it has produced the new residual.
                pre_h = pre_bs = None
            all_messages = None
            if (isinstance(prev_bs, _ba.DecodeRows) and os.getenv("INKLING_DECODE_MESSAGE_BUNDLE") == "1"
                    and self.decode_message_bundle is not None):
                if decode_ctx is not None and os.getenv("INKLING_GROUP_MESSAGE_BUNDLE") == "1":
                    # the driver computes it (_body: as below; the grouped step: with its other rows' bundles)
                    all_messages = yield _ba.BundleRequest(self.decode_message_bundle, prev_bs, prev_h)
                else:
                    all_messages = self.decode_message_bundle.rows(prev_bs, prev_h)
            if isinstance(all_messages, _ba.Messages) and all_messages.normalized is not None:
                units, unit_eps = all_messages.normalized, all_messages.eps
            else:
                units, unit_eps = self.message_units(all_messages) if decode_ctx is not None and unit_rows else (None, None)
            for li, L in enumerate(range(args.loop_start, args.loop_end)):
                msgs = all_messages[li*4:li*4+4] if all_messages is not None else self.message_input[li].rows(prev_bs, prev_h)
                if units is not None:
                    msgs = _ba.Messages(msgs, units[li*4:li*4+4], unit_eps)
                if recycle:
                    # Own these four rows for one visit. No other pass uses
                    # the partially consumed list. The last message also
                    # ends the lifetime of its source bank.
                    msgs = _ba.prefill_depth.VisitMessages(msgs)
                    if L + 1 == args.loop_end:
                        prev_bs = prev_h = None
                yield from run(L, p, msgs, follow=after(L, p))
                if recycle:
                    msgs = None
            if decode_ctx is not None and os.getenv("INKLING_RELEASE_MESSAGES") == "1":
                # All visits in this pass have enqueued their consumers.
                # A suspended generator otherwise keeps the unit vectors
                # live while the grouped driver allocates the next set.
                # Drop Python references only. The queue retains in-flight work.
                units = all_messages = msgs = prev_h = prev_bs = None
            if recycle and p == last_pass:
                pre_h = pre_bs = None
        for L in range(args.loop_end, args.n_layers):
            yield from run(L, 0, follow=after(L, 0))
        if defer_output:
            if decode_ctx is None or taps is not None or S != 1:
                raise ValueError("Only the grouped decode driver can finish the output mix")
            return block_states, h
        h = self.final_input(block_states, h)
        h = self.norm(h)
        if taps is not None:
            taps.append(h)
        return h

    def message_units(self, rows):
        """INKLING_ROW_TAIL_UNIT, decode: the unit-RMS forms of all messages of a loop pass in one program, in place
        of one small program per visit. Returns (rows or None, the eps they were made with)."""
        from .kernels import row_tail
        from .attention.operations import _rownorm_fits, _rownorm_unweighted
        from .kernels.rownorm import normalize_many
        if rows is None or not row_tail.unit_enabled():
            return None, None
        grid = self.mesh_device.compute_with_storage_grid_size()
        if len(rows) > grid.x * grid.y or not all(_rownorm_fits(row, self.D) for row in rows):
            return None, None
        eps = self.layers[self.args.loop_start].q_gate.eps
        return normalize_many(list(rows), [_rownorm_unweighted(rows[0], eps)] * len(rows), ttnn.float32), eps

    def _token_ids(self, h, greedy_rows, *, exclude=None):
        """Choose the first maximum. Leave scores for sampling and prefill untouched."""
        from .kernels.vocab_order import eligible

        if (self.vocab_order is not None and eligible(self.V, h.shape[2])
                and os.getenv("INKLING_VOCAB_WINNER") == "1"):
            from .kernels.vocabulary import project

            x = ttnn.typecast(h, ttnn.bfloat16)
            if self.sample_lookup is not None:
                if exclude is not None:
                    raise RuntimeError("Raw target path requires unrestricted candidate rows")
                from .kernels.vocabulary import project_words
                return project_words(x, self.vocab_strips, self.V, self.ck)
            return project(x, self.vocab_strips, self.V, self.ck, select=self.vocab_order, exclude=exclude)
        if exclude is not None:
            raise ValueError("This scoring path cannot apply a repetition guard")
        return greedy_rows(self._unembed(h), self.softcap)

    def _unembed(self, h, config=None):
        config = self.ck if config is None else config
        x = ttnn.typecast(h, ttnn.bfloat16)
        if self.vocab_strips is not None:
            from .kernels.vocabulary import project
            return project(x, self.vocab_strips, self.V, config)
        return ttnn.matmul(x, self.lm_head, compute_kernel_config=config)

    def _head(self, h, row_major=False):
        """row_major: the caller wants the row-major float32 logits the host reads; with INKLING_ROW_LOGITS=1 (read per
        call) the softcap program writes them itself, else the tiled logits go through ttnn.untilize."""
        logits = self._unembed(h)
        if os.getenv("INKLING_DECODE_LOGIT_SOFTCAP") == "1" and 1 <= logits.shape[-2] <= 16:
            from .kernels.logit_softcap import apply
            if row_major and os.getenv("INKLING_ROW_LOGITS") == "1":
                return apply(logits, self.softcap, row_major=True)
            out = apply(logits, self.softcap)
            return ttnn.untilize(out, use_multicore=True) if row_major else out
        logits = ttnn.typecast(logits, ttnn.float32)
        out = ttnn.mul(ttnn.tanh(ttnn.div(logits, self.softcap)), self.softcap)
        return ttnn.untilize(out, use_multicore=True) if row_major else out

    # ---- entry points ---------------------------------------------------------------------------------
    def _bind_prompt(self, page_table, n_real, S, start, capture, taps, global_page_map, *, mask_ring=False):
        """Materialize constant prompt metadata outside any device trace."""
        from .long_context import ChunkRows, prefill_ring_pages
        if start and (not self.long_context or start % self.block_size or capture is not None):
            raise ValueError("Continuation chunks need a private page-aligned cache")
        tail = None
        # Keep padded activations for the draft. The head and convolution
        # histories need only the real tail. A length-specific slice can add
        # new programs after capture, invalidating all live MTP traces.
        fixed_tail = (self.long_context and (S in (128, 512) or self.pool_global)
                      and os.getenv("INKLING_PACKED_MTP") == "1"
                      and os.getenv("INKLING_MTP_EAGER_TAIL") == "1")
        if (os.getenv("INKLING_EAGER_TAIL") == "1" and capture is None and (taps is None or fixed_tail)
                and S >= 32 and (not start or os.getenv("INKLING_LONG_CONV_STATE") == "1")):
            from .prefill_tail import PrefillTail
            from .traced_prefill import host_tensor
            metadata = host_tensor(torch.tensor([[0,n_real,0,0,0,0,0,0]]),ttnn.uint32)
            descriptor = ttnn.to_device(metadata,self.mesh_device)
            tail = PrefillTail(descriptor,S)
        valid = ChunkRows(n_real, start)
        if start:
            valid.tail = tail if n_real >= 3 else None
        meta = valid if start or tail is None else tail
        if self.pool_global:
            if global_page_map is None:
                raise ValueError("Pooled global prefill requires the request page map")
            meta.global_page_map = global_page_map
        if self.long_context and (start or self.pool_global or S > self.local_blocks*self.block_size):
            if mask_ring:
                from .long_context import replay_ring_pages
                pages = replay_ring_pages(start, n_real, S, self.block_size, self.local_blocks)
                crop = None
            else:
                pages, crop = prefill_ring_pages(start, n_real, S, self.block_size, self.local_blocks)
            meta.local_pages = ttnn.from_torch(torch.tensor([pages], dtype=torch.int32), device=self.mesh_device,
                                               dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
            if crop is not None:
                meta.local_slice = crop
        if self.long_context and os.getenv("INKLING_BAND_PAGED_KV") == "1":
            meta.band_global_pages = page_table
        return meta, tail

    def prefill(self, tokens, page_table, n_real=None, last_row=True, capture=None, start=0, *, taps=None, return_hidden=False, global_page_map=None, _bound=None, image=None):
        """tokens: int32 [1,S] device tensor; page_table: int32 [1,ceil(S/block)] device (block ids for the cache fill).
        n_real <= S: real tokens when the prompt was right-padded to a bucket (pad rows never influence real rows:
        causal; their K/V land in the request's own blocks and are masked in decode). Returns logits for the last real
        row [1,1,1,V] f32 (last_row) or for every row [1,1,S,V] (test paths).
        capture: a seqstate.Capture; the convolutions hand it their state at its positions (read it with
        capture.read(model) afterwards). The prefill's own results do not depend on it."""
        n_real = tokens.shape[-1] if n_real is None else int(n_real)
        S = self.args.prefill_bucket(n_real)                                     # 32-aligned: TILE layouts need it
        if S != tokens.shape[-1]:                                                # right-pad like the vLLM path
            pad = ttnn.zeros((1, S - tokens.shape[-1]), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh_device)
            tokens = ttnn.concat([tokens, pad], dim=-1)
        meta, tail = (self._bind_prompt(page_table, n_real, S, start, capture, taps, global_page_map)
                      if _bound is None else _bound)
        with seqstate.capturing(capture):
            host = getattr(self, "host_embed", None)
            if host is not None:
                if S > host.prompt.shape[0]:
                    raise ValueError("Embedding input exceeds the configured prompt chunk")
                if _bound is None:
                    host.prompt_rows(ttnn.to_torch(tokens))
                h = self._embed(host.indices(S), host.prompt)
            else:
                h = self._embed(tokens)
            if image is not None:
                h = self._image_embedding(h, image, S)
            if S >= 2048 and os.getenv("INKLING_TRIM_PROMPT_ROWS") == "1":
                # Avoid holding the initial FP32 embedding after visit zero.
                visits = self.layer_visits(h, None, page_table, S, meta, taps=taps)
                del h
                h = self._drive_visits(visits)
            else:
                h = self._body(h, None, page_table, S, meta, taps=taps)
        if self._wide_global_requested or self._far_mask_requested:
            # Request-scoped traces freeze the options selected by the final successful prefill.
            long_prompt = start + n_real >= 65536
            self._wide_global_handoff = self._wide_global_requested and long_prompt
            self._far_mask_handoff = self._far_mask_requested and long_prompt
        if return_hidden:
            return h
        if last_row:
            h = (ttnn.slice(h,[0,0,n_real-1,0],[1,1,n_real,self.D]) if tail is None else tail.collect(h,1))
            return self._head(h)
        if S != n_real:                                                          # test path: real rows only
            return ttnn.slice(self._head(h), [0, 0, 0, 0], [1, 1, n_real, self.V])
        return self._head(h)

    def decode(self, token, cur_pos, page_table, local_metadata=None, row_major=False, greedy=False):
        """token: int32 [1,1] device; cur_pos: int32 [1,1] device; page_table: int32 [1,max_pages] device.
        Returns logits [1,1,1,V] f32, tiled, or row-major (row_major, what the host reads); with greedy the token
        (_head_greedy), and the inputs advanced to the next step."""
        ctx = self.decode_context(cur_pos, page_table, local_metadata)
        h = self._body(self._embed(token), ctx, page_table, 1)
        if greedy:
            return self._head_greedy(h, token, cur_pos, local_metadata)
        return self._head(h, row_major=row_major)

    def _head_greedy(self, h, token, cur_pos, local_metadata):
        """INKLING_DEVICE_GREEDY: the head and the softcap program in its greedy form (kernels/logit_softcap.py
        greedy_step): the argmax of the softcapped logits, written into the token input, and the position and the
        sliding ring's metadata advanced to the next step, all on the device. Returns the token, a row-major uint32
        [1, 1, 1, 16] tensor whose first value is the token."""
        if os.getenv("INKLING_DECODE_LOGIT_SOFTCAP") != "1":
            raise ValueError("Greedy decode on the device needs the softcap program (INKLING_DECODE_LOGIT_SOFTCAP=1)")
        from .kernels.logit_softcap import greedy_step
        logits = self._unembed(h)
        ring = None
        if self.long_context:
            sliding = next(layer.attn for layer in self.layers if layer.is_sliding)
            ring = (local_metadata, sliding.max_num_blocks, self.block_size)
        return greedy_step(logits, self.softcap, token, cur_pos, ring=ring)

    def decode_context(self, cur_pos, page_table, local_metadata=None):
        """Build independent masks for the sliding ring and the full sequence cache."""
        options = {}
        if self._wide_global_handoff:
            options["wide_global_decode"] = True
        if self._far_mask_handoff:
            options["skip_far_zero_mask"] = True
        if page_table is None and self.long_context:
            page_table = self._private_decode_pages
        ctx = (cur_pos, page_table, options)
        if self.long_context:
            local_pos = local_metadata[:, -1:]
            local_pages = local_metadata[:, :self.local_blocks]
            return ((local_pos, local_pages, {}), ctx)
        return ctx

    # ---- tt_transformers Generator contract --------------------------------------------------------
    # What the vLLM runner drives through the base Generator.decode_forward (host sampling, one sequence):
    #   prepare_decode_inputs_host -> copy_host_to_device (persistent trace inputs, refreshed in place every
    #   step) -> ttnn_decode_forward (captured once by begin/end_trace_capture, then replayed) ->
    #   read_decode_output (.cpu) -> process_output_decode (torch). The step itself allocates nothing on the
    #   host and reads nothing back, so it is a single trace.
    def switch_mode(self, mode):
        self.mode = mode                                               # one static decode shape: nothing to switch

    def prepare_decode_inputs_host(self, tokens, current_pos, page_table=None, *, skip_global_map=False):
        """Host (device=None) tensors in the Generator's slot order: tokens uint32 [1,1] (what ttnn.embedding
        takes), current_pos int32 [1,1], rope indices (None: no RoPE in this model), page_table int32 [1,pages]."""
        if _DEBUG_INPUTS:                                                 # INKLING_DEBUG_INPUTS=1: what the runner feeds each step
            print(f"[inkling:decode-in] tok {tokens.reshape(-1)[:2].tolist()} pos {current_pos.reshape(-1)[:2].tolist()} "
                  f"pt {page_table.reshape(-1)[:6].tolist() if page_table is not None else None}", flush=True)
        local = None
        if self.long_context:
            from .long_context import decode_pages
            sliding = next(layer.attn for layer in self.layers if layer.is_sliding)
            pos = int(current_pos.reshape(-1)[0])
            local_pos, pages = decode_pages(pos, self.block_size, sliding.max_num_blocks)
            local = ttnn.from_torch(torch.tensor([[*pages, *([0] * (-len(pages) % 8)), local_pos]], dtype=torch.int32),
                                    dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
            if skip_global_map or self._private_decode_pages is not None:
                # A pooled caller that skips this input refresh keeps its live device table.
                page_table = None
            elif self.pool_global:
                if page_table is None:
                    raise ValueError("Pooled global decode requires the request page table")
            else:
                page_table = torch.arange(self.max_num_blocks, dtype=torch.int32)
        tokens = ttnn.from_torch(tokens.reshape(1, 1).to(torch.uint32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        current_pos = ttnn.from_torch(current_pos.reshape(1, 1).to(torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        if page_table is not None:
            page_table = ttnn.from_torch(page_table.reshape(1, -1).to(torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        return tokens, current_pos, local, page_table

    def prepare_inputs_decode(self, tokens, current_pos, page_table=None):
        from models.tt_transformers.tt.common import copy_host_to_device
        return copy_host_to_device(self.prepare_decode_inputs_host(tokens, current_pos, page_table), mesh_device=self.mesh_device)

    def ttnn_decode_forward(self, tokens, current_pos, rot_mat_idxs=None, page_table=None, kv_cache=None,
                            on_device_logits=False, page_tables_per_layer=None):
        """One decode step on the persistent inputs. kv_cache / page_tables_per_layer are the caches this model
        allocated and bound itself (one full-attention KV group), so they are accepted and not consulted.
        on_device_logits (the Generator's device-sampled variant, INKLING_DEVICE_GREEDY): the greedy token instead of
        the logits, and the step's token, position and ring inputs advanced in place, so that the next replay needs
        no input from the host (the plugin's resident decode)."""
        if on_device_logits:
            return self.decode(tokens, current_pos, page_table, rot_mat_idxs, greedy=True), None
        out = self.decode(tokens, current_pos, page_table, rot_mat_idxs, row_major=True)   # [1,1,1,V] f32
        return out, None                                               # row-major for the per-step host read

    def process_output_decode(self, tt_out, B, S=1, is_tokens=False, is_log_probs=False, sample_rows=None):
        """Host ttnn logits [1,1,1,V] -> torch [B, S, V] f32; with is_tokens the greedy token's [1,1,1,16] -> torch
        int64 [B, S]."""
        assert not is_log_probs and sample_rows is None, "Inkling: plain host logits or greedy tokens only"
        assert B == 1 and S == 1, "Inkling adapter: one sequence per decode step (max_num_seqs=1)"
        if is_tokens:
            token = ttnn.to_torch(tt_out).reshape(-1)[:1]
            if token.dtype == torch.uint32:
                token = token.view(torch.int32)
            return token.to(torch.int64).reshape(B, S)
        return ttnn.to_torch(tt_out).reshape(B, S, -1).to(torch.float32)
