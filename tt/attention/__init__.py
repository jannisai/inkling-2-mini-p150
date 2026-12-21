# SPDX-License-Identifier: MIT
"""Inkling-2-Mini attention (sliding / full) for tt_transformers.

    Q = L2Clip(Linear(h) * scale_q)  [+ tau(pos) for full attention once pos+1 >= 8192]
    K = L2Clip(sconv(Linear(k))),  V = RMSNorm(sconv(Linear(v)))     (sconv static for sliding, dynamic for full)
    scores = Q K^T / sqrt(hd) + rel_bias(h, dist);  rel_bias = L2Clip(Linear(h) * scale_rel) @ proj, gathered by dist
    probs = softmax([scores, sink(h)])[..., :-1];   out = Linear((probs V) * sigmoid(Linear_gate(h)))

Prefill (S tokens) keeps the validated unfused path (exact softmax, host one-hot/mask, returns the processed
K/V for the caller to fill the paged cache). Decode (S == 1) is ONE fused kernel,
ttnn.transformer.paged_scaled_dot_product_attention_decode, with
  * K/V written through ttnn.experimental.paged_update_cache (page table),
  * the relative-position bias AND the sliding window AND slot validity in `attn_mask` (the kernel scales
    the mask by `scale`, so the mask carries bias/scale and a finite penalty on invalid slots),
  * Inkling's input-dependent sinks through the kernel's `attention_sink` ([nh,1], pre-divided by `scale` as
    GPT-OSS does): the tensor is a persistent buffer written in place each step with sink_proj(h) of the
    current token (the kernel only requires the shape, not a constant).
Everything in the decode step is a device op on persistent buffers (trace-capturable)."""
import copy
import os
import torch
import ttnn
from .config import AttentionConfig, AttentionProgramConfig
from .weights import AttentionWeights
from .operations import l2_clip, rms_norm, rms_norm_fused, softmax_lastdim, matmul_ck, const_like
from .. import rowprog as _rowprog
from .operations import _HEADROWS, _HEADROWS_SHARDED


class HeadMajorKV(tuple):
    """Internal prefill result whose cache tensors are [KV, sequence, head_dim]."""


class Attention:
    def __init__(self, mesh_device, state_dict, prefix, config: AttentionConfig, layer_num,
                 program_config=None, paged_attention_config=None, tensor_cache_path=None, max_seq_len=None):
        """max_seq_len: whether the full-attention log-scale (tau) can be active (pos + 1 >= n_floor)."""
        self.mesh_device = mesh_device
        self.config = config
        self.layer_num = layer_num
        self.pc = program_config or AttentionProgramConfig()
        self.global_decode_pc = self.pc
        if (not config.is_sliding and os.getenv("INKLING_POSITION_BOUNDED_DECODE") == "1"
                and os.getenv("INKLING_GLOBAL_SDPA_TUNED") == "1"):
            grid = mesh_device.compute_with_storage_grid_size()
            if grid.x >= 11 and grid.y >= 10:
                self.global_decode_pc = AttentionProgramConfig(grid=(11,10), decode_k_chunk_size=128)
        self.weights = AttentionWeights(mesh_device, state_dict, prefix, config, layer_num, tensor_cache_path)
        self.ck = matmul_ck()                                   # f32 projections: HiFi3 floor
        self.prefill_causal_chunks = os.getenv("INKLING_PREFILL_CAUSAL_CHUNKS") == "1"
        self.ck_sdpa = matmul_ck(ttnn.MathFidelity.HiFi2)
        H, KV, hd, D = config.num_heads, config.num_kv_heads, config.head_dim, config.hidden_size
        dram = ttnn.DRAM_MEMORY_CONFIG
        # decode scratch constants
        self.arange_E = ttnn.as_tensor(torch.arange(config.rel_extent, dtype=torch.float32).reshape(1, 1, config.rel_extent, 1),
                                      device=mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=dram)
        # Paged SDPA scales the additive mask along with QK. A small finite penalty
        # can leave nonzero probability on a future KV page from an earlier request.
        self.decode_mask_value = -16384.0 if os.getenv("INKLING_STRICT_CAUSAL_MASK") == "1" else -300.0
        self.neg300 = ttnn.as_tensor(torch.full((1, 1, 1, 1), -300.0), device=mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=dram)
        self.t_range = None
        self.sink_buf = None
        self.kv_mem_cfg = ttnn.create_sharded_memory_config(
            shape=(((KV + 31) // 32) * 32, hd), core_grid=ttnn.num_cores_to_corerangeset(1, ttnn.CoreCoord(8, 8), row_wise=True),
            strategy=ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True)
        padded_heads = ((H + 31) // 32) * 32
        self.q_mem_cfg = ttnn.create_sharded_memory_config(
            shape=(padded_heads, hd), core_grid=ttnn.num_cores_to_corerangeset(1, ttnn.CoreCoord(8, 8), row_wise=True),
            strategy=ttnn.ShardStrategy.HEIGHT, orientation=ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True)
        self.share_decode_scale = os.getenv("INKLING_SHARE_DECODE_SCALE") == "1"
        self.apply_log_scale = (max_seq_len is None) or (max_seq_len >= config.log_scaling_n_floor)
        # ---- fused decode programs (tt/kernels/headrows.py), INKLING_HEADROWS=1 ----
        # K/V of sliding layers: conv + clip/norm + cast + state update. Q and rel bias: scale + clip. With
        # _HEADROWS_SHARDED the K/V/Q results are written as bf16 straight into the sharded tensors the cache and
        # attention ops take; otherwise they stay f32 interleaved and the existing conversion ops follow.
        # Q of a layer whose log-scale tau can be active stays f32: tau multiplies it before the cast.
        # INKLING_ROWPROJ (tt/kernels/rowproj.py): the narrow decode projections as one program over the whole grid.
        # Only descriptors here; the matmul stays for shapes where the kernel is no faster (N >= 2304).
        self.rp_k = self.rp_v = self.rp_rel = None
        dims = lambda w: (w.shape[-2], w.shape[-1])            # noqa: E731  (K, N); ttnn.Shape has no slice access
        if _rowprog.rowproj("KV"):
            self.rp_k = _rowprog.rowproj_get(mesh_device, *dims(self.weights.wk))
            self.rp_v = _rowprog.rowproj_get(mesh_device, *dims(self.weights.wv))
        if _rowprog.rowproj("REL") and self.weights.qb is None:   # with the Q bundle the rel projection is part of it
            self.rp_rel = _rowprog.rowproj_get(mesh_device, *dims(self.weights.w_rel))
        # INKLING_QBUNDLE: Q, output gate, rel-bias query and sink are columns of one weight (weights.qb is its layout),
        # so one program per visit computes all four and the consumers read the result at a tile offset:
        #   Q, rel    the headrows programs below, with x_tile
        #   gate      apply sigmoid to the gate logits and multiply the attention output
        #   sink      tt/kernels/sinkcol.py: scale, round to bf16, write the [H,1] column in place
        # Each consumer has an op-chain fallback that slices the bundle (INKLING_QBUNDLE_GATE=0 / _SINK=0, or
        # INKLING_HEADROWS=0); prefill always slices.
        self._qb = self.weights.qb
        self.group_query_heads = (os.getenv("INKLING_GROUP_QUERY_HEADS") == "1"
                                  and mesh_device.compute_with_storage_grid_size().x >= 3)
        relative_core = (1, 0) if self.group_query_heads else (0, 0)
        self._qb_proj = self._sink_col = self._qb_cfg = None
        if self._qb is not None:
            if _rowprog.qbundle_proj() == "rowproj":
                from ..kernels.rowproj import RowProj, supported_wide
                if supported_wide(mesh_device, D, self._qb.width):
                    self._qb_proj = RowProj(mesh_device, D, self._qb.width)
            elif _rowprog.qbundle_block_w():                 # INKLING_QBUNDLE_BLOCK_W: explicit config for the decode row
                grid = mesh_device.compute_with_storage_grid_size()
                self._qb_cfg = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=(grid.x, grid.y), in0_block_w=_rowprog.qbundle_block_w(),
                    out_subblock_h=1, out_subblock_w=2, per_core_M=1,
                    per_core_N=-(-(self._qb.width // 32) // (grid.x * grid.y)), fuse_batch=True, fused_activation=None,
                    mcast_in0=True)
            if _rowprog.qbundle("SINK"):
                from ..kernels.sinkcol import SinkCol
                self._sink_col = SinkCol(mesh_device, H, 1.0 / config.scaling,
                                         core=(2, 0) if self.group_query_heads else (0, 0))
        self.paired_sliding_kv = None
        self._global_kv_heads = None
        self._q_head = self._rel_head = None
        self._q_direct = False
        self._tau_table = self._q_head_tau = None
        if _HEADROWS:
            from ..kernels.headrows import HeadRows
            p = f"{prefix}." if prefix else ""
            thr = config.qk_l2_clip_threshold
            direct = dict(out_dtype=ttnn.bfloat16, out_memory_config=self.kv_mem_cfg) if _HEADROWS_SHARDED else {}
            if config.is_sliding:
                self.weights.k_conv.attach_head(KV, hd, "clip", thr, **direct)
                value_options = direct
                schedule = os.getenv("INKLING_PAIRED_SLIDING_KV")
                if (schedule in ("heads", "cache", "both") and _HEADROWS_SHARDED
                        and (KV, hd) == (8, 128) and mesh_device.compute_with_storage_grid_size().x >= 2):
                    self.paired_sliding_kv = schedule
                    # The stock fused update requires K and V on disjoint L1 shards.
                    core = ttnn.CoreCoord(1, 0)
                    grid = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
                    value_memory = ttnn.create_sharded_memory_config(
                        shape=(32, hd), core_grid=grid, strategy=ttnn.ShardStrategy.HEIGHT,
                        orientation=ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True)
                    value_options = dict(out_dtype=ttnn.bfloat16, out_memory_config=value_memory, core=(1, 0))
                self.weights.v_conv.attach_head(KV, hd, "rms", config.rms_norm_eps, **value_options)
            # INKLING_GLOBAL_KV_HEADS (read at every decode call): the per-head key clip and value norm of a
            # full-attention layer, after its dynamic convolution, as one program on two workers. The op chain
            # they replace is 17 programs per visit. Stateless and without a scale: no device tensors here.
            if (not config.is_sliding and _HEADROWS_SHARDED and (KV, hd) == (8, 128)
                    and mesh_device.compute_with_storage_grid_size().x >= 2):
                kv_out = dict(out_dtype=ttnn.bfloat16, out_memory_config=self.kv_mem_cfg)
                self._global_kv_heads = (HeadRows(mesh_device, KV, hd, "clip", thr, core=(0, 0), **kv_out),
                                         HeadRows(mesh_device, KV, hd, "rms", config.rms_norm_eps, core=(1, 0), **kv_out))
            tau_possible = config.is_sliding is False and self.apply_log_scale
            self._q_direct = _HEADROWS_SHARDED and not tau_possible
            q_out = dict(out_dtype=ttnn.bfloat16, out_memory_config=self.q_mem_cfg) if self._q_direct else {}
            self._q_head = HeadRows(mesh_device, H, hd, "clip", thr, w=state_dict[p + "q_proj.norm.scale"].float(), **q_out)
            # INKLING_HEAD_TAU=1 (read at every decode call): the head programs of Q and of the relative heads
            # multiply by the position's log scale themselves, read from a table of every position's float32 value
            # (headrows.tau_table), and Q goes straight into the attention op's bf16 shard as in the sliding layers.
            # Replaces the per-step scale chain (10 programs) and the five multiplication programs of a full visit.
            if tau_possible and _HEADROWS_SHARDED and max_seq_len is not None:
                from ..kernels.headrows import tau_table
                self._tau_table = tau_table(mesh_device, max_seq_len, config.log_scaling_n_floor,
                                            config.log_scaling_alpha)
                self._q_head_tau = HeadRows(mesh_device, H, hd, "clip", thr, w=state_dict[p + "q_proj.norm.scale"].float(),
                                            out_dtype=ttnn.bfloat16, out_memory_config=self.q_mem_cfg)
            if config.d_rel % 16 == 0 and config.d_rel <= 128:
                self._rel_head = HeadRows(mesh_device, H, config.d_rel, "clip", config.rel_l2_clip_threshold,
                                          w=state_dict[p + "relative_position_bias.norm.scale"].float(), core=relative_core)
        # INKLING_RELBIAS (tt/kernels/relbias.py): the decode mask as one program per visit, from the relative heads
        # the head program above produces. With INKLING_RELBIAS_HEADS=bf16 it takes them as bf16, so the head program
        # exists a second time with that output. The program object itself is made in bind_paged_cache, which knows
        # the cache length.
        self._relbias = None
        self._rel_head_mask = None                               # the head program that feeds the mask program
        self._relbias_form = _rowprog.relbias_heads()
        if self.weights.rel_table is not None and self._rel_head is not None:
            self._rel_head_mask = self._rel_head
            if self._relbias_form == "bf16":
                from ..kernels.headrows import HeadRows
                p = f"{prefix}." if prefix else ""
                self._rel_head_mask = HeadRows(mesh_device, H, config.d_rel, "clip", config.rel_l2_clip_threshold,
                                               w=state_dict[p + "relative_position_bias.norm.scale"].float(),
                                               core=relative_core, out_dtype=ttnn.bfloat16)
        elif self.weights.rel_table is not None:
            _rowprog.relbias_unused("no head program for the relative heads (INKLING_HEADROWS is off)")

    def fork(self):
        """Per-loop-pass instance: shared projection weights, own conv states, own cache binding."""
        new = copy.copy(self)
        new.weights = self.weights.fork()
        # A warmed source can already own verification buffers. copy.copy
        # would then share the auxiliary sink columns across live requests.
        new._row_sinks = []
        new.kv_cache = None
        return new

    # ---- paged cache ------------------------------------------------------------------------
    def bind_paged_cache(self, kv_cache, block_size, max_num_blocks, sequence_blocks=None):
        """kv_cache: (k, v) each [max_num_blocks, nkv, block_size, hd]. Allocates the decode scratch buffers:
        position table for the rel-bias mask, and the persistent sink buffer ([nh,1] bf16, written in place)."""
        self.kv_cache = kv_cache
        self.block_size = block_size
        self.max_num_blocks = max_num_blocks
        s = (sequence_blocks or max_num_blocks) * block_size                           # mask width = all key positions of the cache
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.t_range = None
        if os.getenv("INKLING_LONG_CONTEXT") != "1":
            self.t_range = self._key_positions(s)
        self.sink_buf = ttnn.as_tensor(torch.zeros(self.config.num_heads, 1, dtype=torch.bfloat16), device=self.mesh_device,
                                       dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram)
        self.S_tot = s
        self._relbias = None
        self._compact_relative = None
        self._long_decode_config = None
        self._long_relative = None
        self._bounded_decode = (os.getenv("INKLING_POSITION_BOUNDED_DECODE") == "1" and not self.config.is_sliding
                                and os.getenv("INKLING_LONG_CONTEXT") == "1" and self.decode_mask_value == -16384.0)

        if self._rel_head_mask is not None:                       # INKLING_RELBIAS: one program writes the mask
            from ..kernels import relbias as _relbias
            cfg, form = self.config, self._relbias_form
            if _relbias.supported(self.mesh_device, cfg.num_heads, cfg.d_rel, cfg.rel_extent, s, 1.0 / cfg.scaling, masked=self.decode_mask_value, heads=form):
                self._relbias = _relbias.get(self.mesh_device, cfg.num_heads, cfg.rel_extent, s, cfg.is_sliding,
                                             1.0 / cfg.scaling, masked=self.decode_mask_value, heads=form)
                if (self._bounded_decode and os.getenv("INKLING_COMPACT_RELATIVE_MASK") == "1"
                        and cfg.num_heads == 24 and cfg.rel_extent == 1024 and block_size == 64 and s >= 8192):
                    chunk = self.global_decode_pc.decode_k_chunk_size
                    width = ((cfg.rel_extent + 64 + chunk - 1) // chunk) * chunk
                    self._compact_relative = _relbias.RelBias(self.mesh_device, cfg.num_heads, cfg.rel_extent,
                        width, False, 1.0 / cfg.scaling, self.decode_mask_value, form, relative_window=True)
                    if (os.getenv("INKLING_LONG_DECODE_GEOMETRY") == "1" and s >= 65536
                            and chunk == 128 and self.global_decode_pc.grid == (11, 10)):
                        long_chunk = 512
                        self._long_decode_config = AttentionProgramConfig(grid=(11, 10), decode_k_chunk_size=long_chunk)
                        width = (cfg.rel_extent + block_size + long_chunk - 1) // long_chunk * long_chunk
                        self._long_relative = _relbias.RelBias(self.mesh_device, cfg.num_heads, cfg.rel_extent,
                            width, False, 1.0 / cfg.scaling, self.decode_mask_value, form, relative_window=True)
            else:
                _rowprog.relbias_unused(f"a cache of {s} slots (the kernel takes multiples of 32)")

    # ---- shared projections -------------------------------------------------------------------
    def _bundle(self, x_q):
        """INKLING_QBUNDLE: x_q @ [Wq | Wgate | Wrel | Wsink] -> [1,1,S,W] float32, the four projections of the query
        input side by side (same arithmetic as the four matmuls: every output column is its own dot product).
        None when the bundle is off."""
        if self._qb is None:
            return None
        w = self.weights.w_qb
        if self._qb_proj is not None and self._qb_proj.fits(x_q, w):          # decode row, INKLING_QBUNDLE_PROJ=rowproj
            return self._qb_proj(x_q, w)
        if self._qb_cfg is not None and x_q.shape[-2] == 1:                   # decode row, INKLING_QBUNDLE_BLOCK_W
            return ttnn.matmul(x_q, w, compute_kernel_config=self.ck, dtype=ttnn.float32, program_config=self._qb_cfg)
        return self._project_rows(x_q, w, ttnn.float32)

    def _stream(self):
        """INKLING_DENSE_STREAM: the packed decode weights, when they were built and the switch is (still) on. With
        several format sets built, the one INKLING_DENSE_STREAM_FORMAT names at the time of the call."""
        sets = self.weights.stream_sets
        if sets is None or os.getenv("INKLING_DENSE_STREAM") != "1":
            return None
        from ..kernels.dense_stream import AttentionStream
        return AttentionStream.selected(sets)

    def _project_out(self, gated, dtype):
        """The output projection of the gated attention rows [1,1,S,H*hd] bf16 -> [1,1,S,D]."""
        if gated.shape[-2] == 1 and dtype == ttnn.float32 and self._stream() is not None:
            out = self._stream().project_out(gated, self.ck)     # one decode row: bank bursts over the packed copy
            if out is not None:
                return out
        return self._project_rows(gated, self.weights.wo, dtype)

    def _prompt_projection(self, x, w, dtype, part, **options):
        # Keep the bundle narrow only when the active head and gate programs can consume it.
        # The expanded form isolates the numerical effect of BF16 output in the paired benchmark.
        narrow = x.shape[-2] in (4096, 8192) and dtype == ttnn.float32 and (
            os.getenv("INKLING_DENSE_OUTPUT", "") in ("all", part))
        y = ttnn.matmul(x, w, compute_kernel_config=self._dense_math(x, part),
                        dtype=ttnn.bfloat16 if narrow else dtype, **options)
        if x.shape[-2] == 4224 and part in ("q", "out") and os.getenv("INKLING_POOL_FIRST4224") == "1":
            from ..kernels.prompt_tail import restore_tail
            restore_tail(x, w, y, self.ck)
        if (narrow and part == "q" and os.getenv("INKLING_PROMPT_NATIVE") == "1"
                and os.getenv("INKLING_REGISTER_HEADS") == "1" and os.getenv("INKLING_LONG_FUSED_SDPA") == "1"
                and self.weights.prefill_lifted_weights is not None and os.getenv("INKLING_PROMPT_HEAD_STRIPE") != "0"):
            return y
        if narrow:
            return ttnn.typecast(y, ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return y

    def _dense_math(self, x, part):
        sweep = os.getenv("INKLING_DENSE_SWEEP", "")
        if sweep == "h2" and x.shape[-2] in (4096, 8192):
            from .dense_schedule import single_phase
            if single_phase(x.shape[-2], part, os.getenv("INKLING_PREFILL_LOFI", "")):
                return matmul_ck(ttnn.MathFidelity.LoFi)
            return self.ck_sdpa
        return self.ck

    def _project_rows(self, x, w, dtype, *, l1_output=False):
        rows = x.shape[-2]
        if rows <= 8 and dtype == ttnn.float32 and x.dtype == w.dtype == ttnn.bfloat16:
            key = {(2304, 6560): "INKLING_DENSE_ROW_Q_STRIP",
                   (3072, 2304): "INKLING_DENSE_ROW_OUT_STRIP"}.get(tuple(w.shape)[-2:])
            strip = int(os.getenv(key, "0")) if key is not None else 0
            if strip:
                from ..kernels.dense_row import project
                return project(x, w, self.ck, strip=strip, block=int(os.getenv("INKLING_DENSE_ROW_BLOCK", "6")))
            if os.getenv("INKLING_DECODE_STOCK_DENSE") == "1":
                from .dense_schedule import stock_options
                options = stock_options(x, w, dtype, l1_output=os.getenv("INKLING_DECODE_DENSE_L1") == "1")
                if options is not None:
                    return ttnn.matmul(x, w, dtype=dtype, compute_kernel_config=self.ck, **options)
        if self.prefill_causal_chunks and rows > self.PREFILL_ROWS:
            parts = [ttnn.matmul(x[:, :, i:min(i + self.PREFILL_ROWS, rows), :], w, compute_kernel_config=self.ck, dtype=dtype)
                     for i in range(0, rows, self.PREFILL_ROWS)]
            return ttnn.concat(parts, dim=2)
        from .dense_schedule import prefill_program
        program = prefill_program(x, w) if dtype == ttnn.float32 else None     # INKLING_PREFILL_PROJECTIONS
        if program is not None:
            opts = {"memory_config": ttnn.L1_MEMORY_CONFIG} if l1_output else {}
            return self._prompt_projection(x, w, dtype, "q" if w.shape[-1] == 6560 else "out",
                                            program_config=program, **opts)
        return ttnn.matmul(x, w, compute_kernel_config=self.ck, dtype=dtype)

    def _seg(self, qb, part):
        """One part of the bundle output as its own tensor [1,1,S,n] (a tile-aligned slice: prefill and fallbacks)."""
        c0, n = getattr(self._qb, part)
        return qb[:, :, :, c0:c0 + n]

    def _q(self, x_q, S, head=False, qb=None, tau=None):
        """head=True (decode only): use the fused program if there is one. Its result is [1,1,H,hd], f32 interleaved
        or, with self._q_direct, already the bf16 sharded tensor the attention op takes.
        qb: the bundle output (self._bundle), when the Q projection is one of its parts.
        tau: (table, position) for the head program's log scale (INKLING_HEAD_TAU), else None."""
        H, hd = self.config.num_heads, self.config.head_dim
        if head and self._q_head is not None:
            q_head = self._q_head if tau is None else self._q_head_tau            # with tau: bf16 into the shard
            if qb is not None:
                return q_head(qb, x_tile=self._qb.tile("q"), tau=tau)          # reads its row inside the bundle
            return q_head(ttnn.matmul(x_q, self.weights.wq, compute_kernel_config=self.ck, dtype=ttnn.float32), tau=tau)
        q_pre = self._seg(qb, "q") if qb is not None else \
            ttnn.matmul(x_q, self.weights.wq, compute_kernel_config=self.ck, dtype=ttnn.float32)
        q_lin = ttnn.mul(q_pre, self.weights.q_scale)                                    # [1,1,S,H*hd] * per-channel scale (HF order)
        if S == 1:                                             # decode: keep [1,1,H,hd] (clip per head over hd)
            return l2_clip(ttnn.reshape(q_lin, (1, 1, H, hd)), self.config.qk_l2_clip_threshold)
        if os.getenv("INKLING_PREFILL_HEAD_NORM") == "1" and hd == 128:
            from ..kernels.prefill_heads import normalize
            return normalize(ttnn.reshape(q_lin, (S, H, hd)), threshold=self.config.qk_l2_clip_threshold)
        return l2_clip(ttnn.reshape(q_lin, (S, H, hd)), self.config.qk_l2_clip_threshold)   # [S,H,hd] f32

    def _kv(self, x_k, x_v, decode, n_real=None, heads_first=False, projected=None, cache_rows=None, *, bf16=False):
        """cache_rows (decode, full attention): ((K cache, position, pages), (V cache, position, pages)) for the
        K and V head programs to write this token's rows into the caches as well (_global_cache_rows). Whether they
        did is left in self.kv_rows_written: only the program pair of INKLING_GLOBAL_KV_HEADS can."""
        self.kv_rows_written = False
        lin = ttnn.float32
        tail = previous = None
        if (not decode and self.config.is_sliding and heads_first and self.config.head_dim == 128
                and x_k.shape[-2] in (2048, 4096, 4224, 8192) and self.weights.k_conv.k == self.weights.v_conv.k == 4
                and os.getenv("INKLING_KV_STENCIL") == "1" and os.getenv("INKLING_STATIC_CONV_PREFILL") == "1"
                and os.getenv("INKLING_REGISTER_HEADS") == "1"):
            from ..prefill_tail import PrefillTail
            previous = getattr(n_real, "tail", None)
            tail = n_real if isinstance(n_real, PrefillTail) else previous

        joint = None
        if tail is not None and x_k is x_v and projected is None:
            from .dense_schedule import joined_prompt_kv
            joint = joined_prompt_kv(x_k, self.weights.wkv_prompt)
        if joint is not None:
            k_lin = v_lin = ttnn.matmul(x_k, self.weights.wkv_prompt, compute_kernel_config=self.ck,
                                        dtype=ttnn.float32, program_config=joint)
        elif projected is not None:
            k_lin, v_lin = projected
        elif decode and lin == ttnn.float32 and self.rp_k is not None and self.rp_v is not None and \
                self.rp_k.fits(x_k, self.weights.wk) and self.rp_v.fits(x_v, self.weights.wv):
            k_lin = self.rp_k(x_k, self.weights.wk)                                    # INKLING_ROWPROJ part KV: [1,1,1,KV*hd] f32
            v_lin = self.rp_v(x_v, self.weights.wv)                                    # (the matmul's arithmetic, 96 cores)
        else:
            from .dense_schedule import prefill_program
            program = None if decode or lin != ttnn.float32 else prefill_program(x_k, self.weights.wk)   # 'fast' only
            options = {} if program is None else {"program_config": program}
            k_lin = self._prompt_projection(x_k, self.weights.wk, lin, "kv", **options)  # [1,1,S,KV*hd]
            v_lin = self._prompt_projection(x_v, self.weights.wv, lin, "kv", **options)
        if decode and getattr(self.weights.k_conv, "head", None) is not None:     # fused: conv + clip/norm + cast + state
            if self.paired_sliding_kv in ("heads", "both"):
                from ..kernels.headrows import sliding_key_value
                return sliding_key_value(self.weights.k_conv.head, self.weights.v_conv.head, k_lin, v_lin)
            k, v = self.weights.k_conv.head(k_lin), self.weights.v_conv.head(v_lin)                 # [1,1,KV,hd]
            if not _HEADROWS_SHARDED:                                              # f32 interleaved -> cache layout
                out = dict(dtype=ttnn.bfloat16, memory_config=self.kv_mem_cfg)
                k, v = ttnn.mul(k, 1.0, **out), ttnn.mul(v, 1.0, **out)
            return k, v
        if tail is not None and k_lin.dtype == v_lin.dtype == ttnn.float32:
            from ..kernels.flat_heads import normalized

            def process(source, conv, clip, eps, offset):
                state = conv.state if previous is not None else None
                out = normalized(source, None, self.config.num_kv_heads, 128, clip, epsilon=eps, bf16=bf16,
                                 stencil=(conv.w, conv.scale, state), offset=offset)
                tail.write_state(conv, source, offset=offset)
                return out

            return (process(k_lin, self.weights.k_conv, self.config.qk_l2_clip_threshold, 1e-6, 0),
                    process(v_lin, self.weights.v_conv, None, self.config.rms_norm_eps, 32 if joint is not None else 0))
        if self.config.is_sliding:
            k_post = self.weights.k_conv(k_lin, decode, n_real); v_post = self.weights.v_conv(v_lin, decode, n_real)
        else:
            k_post = self.weights.k_conv(k_lin, x_k, decode, n_real); v_post = self.weights.v_conv(v_lin, x_v, decode, n_real)
        KV, hd = self.config.num_kv_heads, self.config.head_dim
        if (decode and self._global_kv_heads is not None and os.getenv("INKLING_GLOBAL_KV_HEADS") == "1"
                and all(head.fits(row) for head, row in zip(self._global_kv_heads, (k_post, v_post)))):
            from ..kernels.headrows import normalize_pair
            self.kv_rows_written = cache_rows is not None
            return normalize_pair(*self._global_kv_heads, k_post, v_post, caches=cache_rows)   # [1,1,KV,hd] bf16
        if decode:                                            # land straight in the cache kernel's bf16 sharded layout
            out = dict(dtype=ttnn.bfloat16, memory_config=self.kv_mem_cfg)
            k = l2_clip(ttnn.reshape(k_post, (1, 1, KV, hd)), self.config.qk_l2_clip_threshold, **out)   # [1,1,KV,hd]
            v = ttnn.mul(rms_norm_fused(ttnn.reshape(v_post, (1, 1, KV, hd)), self.config.rms_norm_eps), 1.0, **out)
            return k, v
        if heads_first:
            from ..kernels.flat_heads import normalized
            return (normalized(k_post,None,KV,hd,self.config.qk_l2_clip_threshold,bf16=bf16),
                    normalized(v_post,None,KV,hd,None,epsilon=self.config.rms_norm_eps,bf16=bf16))
        if os.getenv("INKLING_PREFILL_HEAD_NORM") == "1" and hd == 128:
            from ..kernels.prefill_heads import normalize
            k = normalize(ttnn.reshape(k_post, (k_post.shape[-2], KV, hd)), threshold=self.config.qk_l2_clip_threshold)
            v = normalize(ttnn.reshape(v_post, (v_post.shape[-2], KV, hd)), epsilon=self.config.rms_norm_eps)
            return k, v
        k = l2_clip(ttnn.reshape(k_post, (k_post.shape[-2], KV, hd)), self.config.qk_l2_clip_threshold)   # [S,KV,hd]
        v = rms_norm_fused(ttnn.reshape(v_post, (v_post.shape[-2], KV, hd)), self.config.rms_norm_eps)
        return k, v

    def convolves_kv(self, x_k, projected):
        """Whether a full-attention decode row's K and V take the path of convolved_kv (see there)."""
        return not (self.config.is_sliding or projected is None or self._global_kv_heads is None
                    or os.getenv("INKLING_GLOBAL_KV_HEADS") != "1"
                    or getattr(self.weights.k_conv, "head", None) is not None)

    def convolved_kv(self, x_k, x_v, projected):
        """A full-attention decode row's K and V after their dynamic convolutions, before the per-head key clip and
        value norm (self._global_kv_heads), where _kv takes that path (INKLING_GLOBAL_KV_HEADS, the dense stream's
        K and V rows); else None, decided before any program runs. Updates the convolution histories as _kv does.
        The grouped step runs the norms of all its rows as one program (sequence_rows.global_rows)."""
        if not self.convolves_kv(x_k, projected):
            return None
        k_lin, v_lin = projected
        k_post = self.weights.k_conv(k_lin, x_k, True, None)
        v_post = self.weights.v_conv(v_lin, x_v, True, None)
        if not all(head.fits(row) for head, row in zip(self._global_kv_heads, (k_post, v_post))):
            raise ValueError("convolved_kv: the K and V rows do not fit the head programs")
        return k_post, v_post

    def _rel_bias(self, x_q, head=False, qb=None, project=True, gain=None, row_major=False):
        """rel_logits [S,H,d_rel] (clipped) @ proj -> [S,H,E]. qb: the bundle output, when rel is one of its parts."""
        cfg = self.config
        fused = head and self._rel_head is not None and x_q.shape[-2] == 1       # fused scale + clip -> [1,1,H,d_rel]
        if qb is not None and fused:
            rel = self._rel_head(qb, x_tile=self._qb.tile("rel"))                # reads its row inside the bundle
        else:
            # the projection: a part of the bundle, the K-split kernel on a decode row (INKLING_ROWPROJ part REL),
            # or ttnn.matmul
            if qb is not None:
                pre = self._seg(qb, "rel")
            elif self.rp_rel is not None and self.rp_rel.fits(x_q, self.weights.w_rel):
                pre = self.rp_rel(x_q, self.weights.w_rel)                                 # [1,1,1,H*d_rel] f32
            else:
                pre = ttnn.matmul(x_q, self.weights.w_rel, compute_kernel_config=self.ck, dtype=ttnn.float32)
            if fused:
                rel = self._rel_head(pre)
            else:
                rel = ttnn.mul(pre, self.weights.rel_scale)
                rel = l2_clip(ttnn.reshape(rel, (x_q.shape[-2], cfg.num_heads, cfg.d_rel)), cfg.rel_l2_clip_threshold)
        S = x_q.shape[-2]
        if gain is not None:
            rel = ttnn.mul(ttnn.reshape(rel, (S, cfg.num_heads, cfg.d_rel)), ttnn.reshape(gain, (S, 1, 1)))
        if not project:
            return rel
        rl = ttnn.matmul(ttnn.reshape(rel, (S * cfg.num_heads, cfg.d_rel)), self.weights.rel_proj, compute_kernel_config=self.ck)
        if row_major:
            # The softmax consumes row-major bias. Untilize while the two
            # outer dimensions are still flat, before padding to 32 heads.
            rl = ttnn.to_layout(rl, ttnn.ROW_MAJOR_LAYOUT)
        return ttnn.reshape(rl, (S, cfg.num_heads, cfg.rel_extent))

    def _rel_heads(self, x_q, qb, tau=None):
        """Decode, INKLING_RELBIAS: the scaled and clipped relative heads [1,1,H,d_rel] for the mask program, float32
        or bf16 as that program takes them (one head program, reading the bundle at its tile offset or the separate
        projection). tau: (table, position) for the head program's log scale, else None."""
        if qb is not None:
            return self._rel_head_mask(qb, x_tile=self._qb.tile("rel"), tau=tau)
        if self.rp_rel is not None and self.rp_rel.fits(x_q, self.weights.w_rel):
            pre = self.rp_rel(x_q, self.weights.w_rel)                                     # INKLING_ROWPROJ part REL
        else:
            pre = ttnn.matmul(x_q, self.weights.w_rel, compute_kernel_config=self.ck, dtype=ttnn.float32)
        return self._rel_head_mask(pre, tau=tau)

    def _head_tau(self, position):
        """INKLING_HEAD_TAU: (table, position) when the head programs scale Q and the relative heads themselves."""
        if self._q_head_tau is None or os.getenv("INKLING_HEAD_TAU") != "1":
            return None
        from ..kernels.headrows import tau_fits
        return (self._tau_table, position) if tau_fits(self._tau_table, position) else None

    def _global_cache_rows(self, position, pages):
        """INKLING_GLOBAL_KV_ROWS=1 (read at every call), full-attention decode with INKLING_GLOBAL_KV_HEADS: the
        caches for the K and V head programs to write this token's rows into, when they can (headrows.cache_row_fits:
        bf16 caches), else None. Replaces the two cache update programs of a full visit."""
        if (self.config.is_sliding or self._global_kv_heads is None or os.getenv("INKLING_GLOBAL_KV_ROWS") != "1"
                or self.kv_cache is None or position is None or pages is None):
            return None
        from ..kernels.headrows import cache_row_fits
        caches = (self.kv_cache[0], self.kv_cache[1])
        if not all(cache_row_fits(head, cache, position, pages) for head, cache in zip(self._global_kv_heads, caches)):
            return None
        return tuple((cache, position, pages) for cache in caches)

    def _decode_tau(self, cur_pos, shared):
        """The log scale of this step's position as a [1,1,1,1] float32 device tensor (op chain), shared by the
        layers of a step when INKLING_SHARE_DECODE_SCALE=1."""
        cfg = self.config
        # The model creates a new shared dictionary for each position. The trace
        # replays this device calculation from its refreshed position tensor.
        key = ("decode_log_scale", cfg.log_scaling_n_floor, cfg.log_scaling_alpha)
        cache = shared if self.share_decode_scale else None
        tau = cache.get(key) if cache is not None else None
        if tau is None:
            pos_f = ttnn.reshape(ttnn.typecast(cur_pos, ttnn.float32), (1, 1, 1, 1)) + 1.0
            floor_ratio = ttnn.maximum(ttnn.div(pos_f, cfg.log_scaling_n_floor), pos_f * 0 + 1.0)
            tau = ttnn.add(ttnn.mul(ttnn.log(floor_ratio), cfg.log_scaling_alpha), 1.0)
            if cache is not None:
                cache[key] = tau
        return tau

    def _out(self, attn_heads, x_q, S, bf16_out=False, gate_pre=None, return_gated=False):
        """attn_heads [S,H,hd] or [1,1,S,H*hd] f32 -> gated output projection [1,1,S,D], float32 by default."""
        H, hd = self.config.num_heads, self.config.head_dim
        out = ttnn.reshape(attn_heads, (1, 1, S, H * hd))
        if gate_pre is None:
            gate_pre = ttnn.matmul(x_q, self.weights.w_gate, compute_kernel_config=self.ck, dtype=ttnn.float32)
        gate = ttnn.sigmoid(gate_pre)
        gated = ttnn.typecast(ttnn.mul(out, gate), ttnn.bfloat16)
        if return_gated:
            return gated
        return self._project_out(gated, ttnn.bfloat16 if bf16_out else ttnn.float32)

    def _rel_bias_rows(self, rl, rel_tables, c0, S):
        """Rel-position bias for query rows c0..c0+n (rl [n,H,E] f32): bias[s,h,t] = rl[s,h,e_idx[s,t]] * valid[s,t]
        -> [H,n,S] f32. Rows go in 32-row chunks, and the one-hot oh = eq(arange_E, e_idx[rows]) is additionally
        split along the rel extent E so no transient exceeds ~100 MB ([1,32,E,S] f32 is 256 MB at S=2048; the
        device has ~0.5 GB left after the weights). A dense [S,E,S] one-hot would be 17 GB at S=2048."""
        if os.getenv("INKLING_DIRECT_PREFILL_BIAS") == "1":
            from ..kernels.prefill_relative import bias_rows
            return bias_rows(rl, c0, S)
        H, E = self.config.num_heads, self.config.rel_extent
        n = rl.shape[0]
        E_chunk = E if S <= 512 else (512 if S <= 1024 else 256)
        rl2 = ttnn.reshape(rl, (n, H * E))
        e_idx, valid = rel_tables
        pieces = []
        for c in range(0, n, 32):
            m = min(32, n - c)
            e_c = ttnn.reshape(e_idx[c0 + c: c0 + c + m], (1, m, 1, S))               # [1,m,1,S]
            v_c = ttnn.reshape(valid[c0 + c: c0 + c + m], (1, m, 1, S))
            acc = None
            for e0 in range(0, E, E_chunk):
                e1 = min(E, e0 + E_chunk)
                oh = ttnn.typecast(ttnn.eq(self.arange_E[:, :, e0:e1], e_c), ttnn.float32)   # [1,m,e1-e0,S]
                oh = ttnn.mul(oh, v_c)
                rl_c = ttnn.reshape(rl2[c: c + m], (1, m, H, E))
                part = ttnn.matmul(ttnn.reshape(rl_c[:, :, :, e0:e1], (1, m, H, e1 - e0)), oh, compute_kernel_config=self.ck)
                acc = part if acc is None else ttnn.add(acc, part)                     # [1,m,H,S]
            pieces.append(acc)
        bias = pieces[0] if len(pieces) == 1 else ttnn.concat(pieces, dim=1)         # [1,n,H,S]
        return ttnn.permute(ttnn.reshape(bias, (n, H, S)), (1, 0, 2))                  # [H,n,S]

    # ---- prefill (S tokens) --------------------------------------------------------------------
    PREFILL_ROWS = 128   # query rows per attention chunk: keeps scores/bias/probs at [H,128,S] (25 MB at S=2048)

    def prefill(self, x_q, x_k, x_v, rel_tables, attention_mask, n_real=None, cache_heads_first=False):
        """x_*: [1,1,S,D] f32. rel_tables = (e_idx [S,S], valid [S,S]) f32 and attention_mask [1,S,S] f32
        (static per S). n_real <= S: real-token count when the prompt was right-padded to a bucket.
        Returns (out [1,1,S,D] f32, (k [S,KV,hd], v [S,KV,hd]) processed K/V for the cache)."""
        cfg = self.config
        H, KV, hd = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        S = x_q.shape[-2]
        assert S % 32 == 0, f"prefill needs a 32-aligned length (bucket), got {S}"      # TILE layouts
        # INKLING_QBUNDLE: one projection for Q, gate, rel and sink; its parts are sliced out and the [S,W] result is
        # freed before the attention chunks (the gate logits are only needed at the end).
        qb = self._bundle(x_q)
        if (os.getenv("INKLING_LONG_FUSED_SDPA") == "1" and qb is not None and S>=128
                and (getattr(n_real,"start",0) or S>2048 or (S>=512 and os.getenv("INKLING_INITIAL_BAND") == "1"))
                and (cfg.is_sliding or hasattr(n_real,"band_global_pages") or getattr(n_real,"start",0)<32768)):
            from ..kernels.band_sdpa import attention
            return attention(self,x_q,x_k,x_v,qb,n_real,cache_heads_first)
        if getattr(n_real, "start", 0) or (S > 2048 and not cfg.is_sliding and os.getenv("INKLING_WIDE_PREFILL") == "1"):
            if not cfg.is_sliding and getattr(n_real, "start", 0) and hasattr(n_real, "global_page_map"):
                raise ValueError("Continuation prefill on pooled KV requires the mapped attention reader")
            from ..long_context import attend_chunk
            return attend_chunk(self, x_q, x_k, x_v, qb, n_real)
        sink_pre = self._seg(qb, "sink") if qb is not None else None
        local = os.getenv("INKLING_LOCAL_ATTENTION") == "1" and 256 <= S <= (8192 if os.getenv("INKLING_WIDE_PREFILL") == "1" and cfg.is_sliding else 2048) and (H, KV, hd) == (24, 8, 128)
        flat_output = local and qb is not None and os.getenv("INKLING_FLAT_OUTPUT") == "1"
        gate_pre = self._seg(qb, "gate") if qb is not None and not flat_output else None
        # Preserve the short path's score products, softmax, output gate
        # and cache precision. Only the input and output layouts change.
        short_tiles = (
            S == 128 and qb is not None and (H, KV, hd) == (24, 8, 128)
            and os.getenv("INKLING_SHORT_TILES") == "1"
            and all(os.getenv("INKLING_" + key) == "1" for key in (
                "GROUPED_QK", "FLAT_HEADS", "FLAT_KV", "PREFILL_HEAD_NORM",
                "BOUNDED_ATTENTION", "DIRECT_PREFILL_BIAS", "SCORE_SOFTMAX"))
        )
        flat = short_tiles or (local and os.getenv("INKLING_FLAT_HEADS") == "1" and qb is not None)
        if flat:
            from ..kernels.flat_heads import normalized as clipped
            q = clipped(qb,self.weights.q_scale,H,hd,cfg.qk_l2_clip_threshold,self._qb.tile("q"))
        else:
            q = self._q(x_q, S, qb=qb)
        flat_kv = short_tiles or (local and os.getenv("INKLING_FLAT_KV") == "1")
        if flat_kv:
            k,v = self._kv(x_k,x_v,decode=False,n_real=n_real,heads_first=True)
        else:
            k,v = self._kv(x_k,x_v,decode=False,n_real=n_real)
        if local:
            from ..kernels.local_attention import attend
            weights = None
            if os.getenv("INKLING_LOCAL_RELATIVE") == "1" and cfg.d_rel == 16:
                if flat:
                    relative = clipped(qb,self.weights.rel_scale,H,cfg.d_rel,cfg.rel_l2_clip_threshold,self._qb.tile("rel"))
                else:
                    rel_heads = self._rel_bias(x_q, qb=qb, project=False)
                    relative = ttnn.pad(ttnn.permute(rel_heads,(1,0,2)),[(0,0),(0,0),(0,16)],0.0)
                weights = self.weights.rel_proj
            else:
                relative = self._rel_bias(x_q, qb=qb)
            sinks = sink_pre if sink_pre is not None else ttnn.matmul(
                x_q, self.weights.w_sink, compute_kernel_config=self.ck, dtype=ttnn.float32)
            key = ttnn.permute(k,(0,2,1) if flat_kv else (1,2,0))
            values = v if flat_kv else ttnn.permute(v,(1,0,2))
            heads = attend(q if flat else ttnn.permute(q, (1,0,2)), key, values,
                           relative, ttnn.reshape(sinks, (S,H)), cfg.scaling,
                           cfg.sliding_window if cfg.is_sliding else 0, relative_weights=weights)
            if flat_kv:
                state = HeadMajorKV((k,v)) if cache_heads_first else (ttnn.permute(k,(1,0,2)),ttnn.permute(v,(1,0,2)))
            else:
                state = (k,v)
            if flat_output:
                from ..kernels.prefill_gate import attn_output
                gated = attn_output(heads, qb, self._qb.tile("gate"))
                return self._project_rows(gated, self.weights.wo, ttnn.float32), state
            return self._out(ttnn.permute(heads,(1,0,2)), x_q, S, gate_pre=gate_pre), state
        rep = H // KV
        grouped = os.getenv("INKLING_GROUPED_QK") == "1"
        if grouped:
            k_h = ttnn.permute(k, (0, 2, 1) if short_tiles else (1, 2, 0))
            v_h = v if short_tiles else ttnn.permute(v, (1, 0, 2))
        else:
            k_h = ttnn.permute(ttnn.reshape(ttnn.repeat(ttnn.reshape(k, (S, KV, 1, hd)), (1, 1, rep, 1)), (S, H, hd)), (1, 2, 0))   # [H,hd,S]
            v_h = ttnn.permute(ttnn.reshape(ttnn.repeat(ttnn.reshape(v, (S, KV, 1, hd)), (1, 1, rep, 1)), (S, H, hd)), (1, 0, 2))   # [H,S,hd]
        rl_all = self._rel_bias(x_q, qb=qb, row_major=short_tiles)  # [S,H,E]
        if qb is not None:
            ttnn.deallocate(qb)
        sink = sink_pre if sink_pre is not None else \
            ttnn.matmul(x_q, self.weights.w_sink, compute_kernel_config=self.ck, dtype=ttnn.float32)   # raw sink (HF adds it unscaled)
        row_softmax = os.getenv("INKLING_SCORE_SOFTMAX") == "1" and os.getenv("INKLING_BOUNDED_ATTENTION") == "1" and os.getenv("INKLING_DIRECT_PREFILL_BIAS") == "1"
        sink_rows = ttnn.reshape(sink, (S, H))
        if not row_softmax:
            sink = ttnn.unsqueeze(ttnn.permute(sink_rows, (1, 0)), dim=-1)
        outs = []
        bounded = os.getenv("INKLING_BOUNDED_ATTENTION") == "1" and os.getenv("INKLING_DIRECT_PREFILL_BIAS") == "1"
        chunk_rows = int(os.getenv("INKLING_BOUNDED_QUERY_ROWS", "256")) if bounded else self.PREFILL_ROWS
        if chunk_rows < 32 or chunk_rows % 32:
            raise ValueError("bounded query rows must be a positive multiple of 32")
        for c in range(0, S, chunk_rows):
            n = min(chunk_rows, S - c)
            end = c + n if bounded else S
            start = max(0, ((c - cfg.sliding_window + 1) // 32) * 32) if bounded and cfg.is_sliding else 0
            key_chunk = k_h[:, :, start:end] if start or end < S else k_h
            q_c = q[:, c:c+n, :] if short_tiles else ttnn.permute(q[c:c+n], (1, 0, 2))
            if grouped:
                q_c = ttnn.reshape(q_c, (KV, rep*n, hd))
            scores = ttnn.matmul(q_c, key_chunk, compute_kernel_config=self.ck)
            if grouped:
                scores = ttnn.reshape(scores, (H, n, end-start))
            scores = ttnn.mul(scores, cfg.scaling)
            keys = c+n-start if self.prefill_causal_chunks else end-start
            if row_softmax:
                from ..kernels.score_softmax import fused
                probs = fused(scores, rl_all[c:c+n], sink_rows[c:c+n,:], c-start,
                              cfg.sliding_window if cfg.is_sliding else 0)
            else:
                if bounded and os.getenv("INKLING_CAUSAL_RELATIVE") == "1":
                    from ..kernels.prefill_relative import bias_rows
                    bias = bias_rows(rl_all[c:c+n], c-start, end-start, window=cfg.sliding_window if cfg.is_sliding else 0)
                    scores = ttnn.add(scores, bias)
                else:
                    scores = ttnn.add(ttnn.add(scores, self._rel_bias_rows(rl_all[c: c + n], rel_tables, c-start, end-start)),
                                      ttnn.reshape(attention_mask[:, c:c+n, start:end], (1, n, end-start)))
                sink_c = sink[:, c: c + n, :]                                               # [H,n,1]
                # Keep the sink in the softmax. All keys past the final query in the chunk have zero probability.
                probs = ttnn.slice(softmax_lastdim(ttnn.concat([scores, sink_c], dim=-1)), [0, 0, 0], [H, n, keys])
            values = v_h[:, start:start+keys, :] if start or keys < S else v_h
            if grouped:
                probs = ttnn.reshape(probs, (KV, rep*n, keys))
            attended = ttnn.matmul(probs, values, compute_kernel_config=self.ck)
            if grouped:
                attended = ttnn.reshape(attended, (H, n, hd))
            outs.append(attended if short_tiles else ttnn.permute(attended, (1, 0, 2)))
        out = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=1 if short_tiles else 0)
        state = (k, v)
        if short_tiles:
            from ..kernels.flat_heads import join_heads
            out = join_heads(out)
            state = HeadMajorKV((k, v)) if cache_heads_first else (
                ttnn.permute(k, (1, 0, 2)), ttnn.permute(v, (1, 0, 2)))
        return self._out(out, x_q, S, gate_pre=gate_pre), state

    # ---- decode (S == 1) ------------------------------------------------------------------------
    def _key_positions(self, size):
        return ttnn.as_tensor(torch.arange(size, dtype=torch.float32).reshape(1, 1, 1, size),
                              device=self.mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                              memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _static_mask(self, cur_pos, shared):
        """Layer-independent pieces of the decode mask, built once per step and shared by every attention of
        the step (the per-layer part is only the rel-bias projection): the one-hot rel-position table
        onehot [1,E,s] (bias = rl @ onehot), keep_s = 1{0 <= pos - t < E} / scale [1,1,1,s], and per layer type
        the finite penalty for keys outside the (windowed) causal range [1,1,1,s]."""
        cfg = self.config
        key = "sliding" if cfg.is_sliding else "full"
        if "onehot" not in shared:
            if self.t_range is None:
                self.t_range = self._key_positions(self.S_tot)
            s = self.S_tot
            pos_f = ttnn.reshape(ttnn.typecast(cur_pos, ttnn.float32), (1, 1, 1, 1))     # [1,1,1,1]
            dist = ttnn.reshape(ttnn.sub(pos_f, self.t_range), (1, 1, 1, s))            # pos - t for every key slot t
            ge0 = ttnn.typecast(ttnn.ge(dist, 0.0), ttnn.float32)                      # t <= pos
            in_E = ttnn.typecast(ttnn.lt(dist, float(cfg.rel_extent)), ttnn.float32)   # rel bias / window extent
            e_idx = ttnn.minimum(ttnn.maximum(dist, 0.0), float(cfg.rel_extent - 1))
            onehot = ttnn.typecast(ttnn.eq(self.arange_E, e_idx), ttnn.float32)        # [1,1,E,s]
            shared["onehot"] = ttnn.reshape(onehot, (1, cfg.rel_extent, s))
            shared["keep_s"] = ttnn.mul(ttnn.mul(ge0, in_E), 1.0 / cfg.scaling)        # bias * keep / scale
            shared["ge0"], shared["in_E"] = ge0, in_E
        if key not in shared:
            valid = shared["ge0"] if key == "full" else ttnn.mul(shared["ge0"], shared["in_E"])
            shared[key] = ttnn.mul(ttnn.sub(valid, 1.0), -self.decode_mask_value)                         # zero on valid keys
        return shared["onehot"], shared["keep_s"], shared[key]

    def decode(self, x_q, x_k, x_v, cur_pos, page_table, shared=None, qb=None, return_gated=False, projected_kv=None, defer_sliding=False, prepared_heads=None, prepared_relative_mask=None, cached_kv=False):
        """x_*: [1,1,1,D] f32. cur_pos: int32 [1,1] device; page_table: int32 [1,max_pages] device.
        shared: dict reused across the layers of one step (see _static_mask).
        Returns out [1,1,1,D] f32. K/V of this token are written to the cache (cached_kv: the head programs that
        prepared them did it already, slot_heads.cache_rows)."""
        cfg = self.config
        H = cfg.num_heads
        ck = self.ck
        if qb is None and projected_kv is None and prepared_heads is None and self._stream() is not None:
            # INKLING_DENSE_STREAM: the Q bundle, K and V projections of this token as one program. The bundle row
            # has the same columns as _bundle's, so every consumer below reads it at the same tile offsets.
            streamed = self._stream().qkv(x_q, x_k, x_v, ck)
            if streamed is not None:
                qb, projected_kv = streamed[0], (streamed[1], streamed[2])
        qb = self._bundle(x_q) if qb is None else qb                              # INKLING_QBUNDLE: [1,1,1,W] f32, else None
        grouped = (self.group_query_heads and qb is not None and self._q_head is not None
                   and self._relbias is not None and self._rel_head_mask is not None
                   and self._sink_col is not None and self._sink_col.fits(qb, self.sink_buf, self._qb.tile("sink")))
        if (prepared_heads is None and grouped and os.getenv("INKLING_SLIDING_HEADS") == "1"
                and self.rp_k is not None and self.rp_v is not None):
            from ..kernels.slot_heads import cache_rows, can_group, prepare
            if can_group(self) and self.rp_k.fits(x_k, self.weights.wk) and self.rp_v.fits(x_v, self.weights.wv):
                projected = projected_kv
                if projected is None:
                    projected = (self.rp_k(x_k, self.weights.wk), self.rp_v(x_v, self.weights.wv))
                caches = cache_rows([self], [(cur_pos, page_table)])
                prepared_heads = prepare([self], [qb], [projected], caches=caches)[0]
                cached_kv = caches is not None
        head_tau = None if prepared_heads is not None else self._head_tau(cur_pos)
        if prepared_heads is not None:
            q, relative_heads, k_d, v_d = prepared_heads
        elif grouped:
            from ..kernels.headrows import query_bundle_outputs
            offsets = (self._qb.tile("q"), self._qb.tile("rel"), self._qb.tile("sink"))
            q, relative_heads = query_bundle_outputs(qb, self._q_head if head_tau is None else self._q_head_tau,
                                                     self._rel_head_mask, self._sink_col, self.sink_buf, offsets,
                                                     tau=head_tau)
        else:
            q = self._q(x_q, 1, head=True, qb=qb, tau=head_tau)
        tau = None
        if cfg.is_sliding is False and self.apply_log_scale and head_tau is None:
            tau = self._decode_tau(cur_pos, shared)
            q = ttnn.mul(q, tau)
        if prepared_heads is None:
            k_d, v_d = self._kv(x_k, x_v, decode=True, projected=projected_kv,
                                cache_rows=self._global_cache_rows(cur_pos, page_table))
            cached_kv = cached_kv or self.kv_rows_written
        if not cached_kv:                         # else INKLING_HEADROWS_CACHE_WRITE / _GLOBAL_KV_ROWS: written already
            self.write_cache_rows(k_d, v_d, cur_pos, page_table)
        if (prepared_heads is not None and qb is not None and not defer_sliding and cfg.is_sliding
                and os.getenv("INKLING_ATTN_ROW") == "1" and getattr(self.weights, "attn_row_table", None) is not None):
            # INKLING_ATTN_ROW: scores, relative bias, mask, softmax with the sink, values and the output gate of
            # this row as one program (tt/kernels/attn_row.py) instead of the mask program, the sliding attention
            # and the gate program. The cache rows of this token are written above.
            from ..kernels import attn_row
            gate_tile = self._qb.tile("gate")
            table = attn_row.layer_table(self.weights)
            if attn_row.fits(q, relative_heads, table, *self.kv_cache, cur_pos, page_table, self.sink_buf, qb, gate_tile):
                gated = attn_row.attend(q, relative_heads, table, *self.kv_cache, cur_pos, page_table, self.sink_buf,
                                        qb, gate_tile, cfg.scaling)
                if return_gated:
                    return gated
                return self._project_out(gated, ttnn.float32)
        # [1,1,H,hd] bf16, SDPA layout (typecast cannot reshard); the fused Q program may have produced it already
        q_d = q if self._q_direct or head_tau is not None else ttnn.mul(q, 1.0, dtype=ttnn.bfloat16,
                                                                          memory_config=self.q_mem_cfg)
        # ---- attn_mask [1,1,H,s] = bias/scale on valid keys (causal + window), a finite penalty elsewhere ----
        mask_bf16 = prepared_relative_mask
        relative_extent = 0
        wide = self._long_relative is not None and shared is not None and shared.get("wide_global_decode", False)
        if mask_bf16 is None and self._relbias is not None:
            # INKLING_RELBIAS: one program from the relative heads, the position and the reversed table. No
            # one-hot, so nothing here grows with the cache length and the per-step mask pieces are not built.
            rel = relative_heads if grouped else self._rel_heads(x_q, qb, tau=head_tau)
            if tau is not None:
                rel = ttnn.mul(rel, tau, dtype=rel.dtype)
            if self._relbias.fits(rel, cur_pos, self.weights.rel_table):
                op = self._long_relative if wide else (self._compact_relative or self._relbias)
                mask_bf16 = op(rel, cur_pos, self.weights.rel_table)
                if self._compact_relative is not None:
                    relative_extent = cfg.rel_extent
            else:
                _rowprog.relbias_unused(f"heads {tuple(rel.shape)} {rel.dtype} or position {tuple(cur_pos.shape)} {cur_pos.dtype} "
                                        "are not what the program reads")
        if mask_bf16 is None:
            onehot, keep_s, invalid = self._static_mask(cur_pos, shared if shared is not None else {})
            gain = self._decode_tau(cur_pos, shared) if head_tau is not None else tau   # this head program has no table
            rl = ttnn.reshape(self._rel_bias(x_q, head=True, qb=qb, gain=gain), (1, H, cfg.rel_extent))  # [1,H,E]
            bias = ttnn.matmul(rl, onehot, compute_kernel_config=self.ck)              # [1,H,s]
            mask_bf16 = ttnn.add(ttnn.mul(ttnn.reshape(bias, (1, 1, H, onehot.shape[-1])), keep_s), invalid, dtype=ttnn.bfloat16)
        # sink: the kernel multiplies attention_sink by `scale`, so pass sink/scale (HF adds the raw sink).
        if not grouped:
            if qb is not None and self._sink_col is not None and self._sink_col.fits(qb, self.sink_buf, self._qb.tile("sink")):
                # one program: the sink's row inside the bundle -> * 1/scale -> bf16 -> the [H,1] column, in place
                self._sink_col(qb, self.sink_buf, x_tile=self._qb.tile("sink"))
            else:
                sink_pre = self._seg(qb, "sink") if qb is not None else \
                    ttnn.matmul(x_q, self.weights.w_sink, compute_kernel_config=ck, dtype=ttnn.float32)
                sink = ttnn.mul(sink_pre, 1.0 / cfg.scaling, dtype=ttnn.bfloat16)      # [1,1,1,H]
                ttnn.assign(ttnn.reshape(sink, (H, 1)), self.sink_buf)                 # in place (value, destination)
        if defer_sliding:
            if not cfg.is_sliding or self._bounded_decode:
                raise ValueError("Only sliding attention can be deferred to a grouped launch")
            return q_d, *self.kv_cache, cur_pos, page_table, mask_bf16, self.sink_buf
        if self._bounded_decode:
            from ..kernels.band_sdpa.decode import attend
            skip_far = bool(relative_extent) and (wide or bool(shared and shared.get("skip_far_zero_mask")))
            out = attend(q_d, *self.kv_cache, cur_pos, page_table, mask_bf16, self.sink_buf, scale=cfg.scaling,
                         config=(self._long_decode_config if wide and relative_extent else self.global_decode_pc).get_decode_sdpa_config(),
                         compute=self.ck_sdpa, relative_extent=relative_extent, skip_far=skip_far)
        elif self._bound_sliding(q_d, cur_pos):
            # INKLING_SLIDING_BOUNDED_DECODE: the same position bound on the sliding ring. The ring's pages arrive
            # in chronological order with a local position, so everything behind that position's 64-token page is
            # future and already masked: the kernels stop there instead of visiting all 17 pages. Past the first
            # 1,024 tokens the local position sits in the last page and the program does what the stock one does.
            from ..kernels.band_sdpa.decode import attend
            from .config import sliding_decode_pc
            out = attend(q_d, *self.kv_cache, cur_pos, page_table, mask_bf16, self.sink_buf, scale=cfg.scaling,
                         config=sliding_decode_pc(self.pc).get_decode_sdpa_config(), compute=self.ck_sdpa)
        else:
            out = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                q_d, self.kv_cache[0], self.kv_cache[1], cur_pos_tensor=cur_pos, page_table_tensor=page_table,
                scale=cfg.scaling, is_causal=False, attn_mask=mask_bf16, attention_sink=self.sink_buf,
                program_config=self.pc.get_decode_sdpa_config(), compute_kernel_config=self.ck_sdpa,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )                                                                         # [1,1,H,hd] bf16
        return self.finish_decode_attention(out, x_q, qb, return_gated)

    def write_cache_rows(self, k_d, v_d, cur_pos, page_table):
        """This token's K and V rows [1,1,KV,hd] into the paged caches at the position (decode)."""
        if self.paired_sliding_kv in ("cache", "both"):
            ttnn.experimental.paged_fused_update_cache(self.kv_cache[0], k_d, self.kv_cache[1], v_d,
                                                      update_idxs_tensor=cur_pos, page_table=page_table)
        else:
            ttnn.experimental.paged_update_cache(self.kv_cache[0], k_d, update_idxs_tensor=cur_pos, page_table=page_table)
            ttnn.experimental.paged_update_cache(self.kv_cache[1], v_d, update_idxs_tensor=cur_pos, page_table=page_table)

    def _bound_sliding(self, q, position):
        """Whether this decode call runs the sliding attention with the position-bounded kernels (switch read at
        every call). Needs the long-context ring (chronological pages, local position), the strict future mask and
        the geometry the bounded program takes; the native extension is part of images built with
        INKLING_BUILD_BAND_SDPA=1."""
        return (self.config.is_sliding and os.getenv("INKLING_SLIDING_BOUNDED_DECODE") == "1"
                and os.getenv("INKLING_LONG_CONTEXT") == "1" and self.decode_mask_value == -16384.0
                and tuple(q.shape) == (1, 1, 24, 128) and tuple(position.shape) == (1, 1)
                and self.kv_cache[0].shape[2] == 64)

    def finish_decode_attention(self, out, x_q, qb, return_gated):
        H, hd = self.config.num_heads, self.config.head_dim
        if qb is not None and os.getenv("INKLING_DECODE_ATTN_GATE") == "1":
            from ..kernels.prefill_gate import decode_attn_output
            gated = decode_attn_output(out, qb, self._qb.tile("gate"))
            if return_gated:
                return gated
            return self._project_out(gated, ttnn.float32)
        out_f = ttnn.typecast(ttnn.reshape(out, (1, H, hd)), ttnn.float32)
        return self._out(out_f, x_q, 1, return_gated=return_gated, gate_pre=self._seg(qb, "gate") if qb is not None else None)
