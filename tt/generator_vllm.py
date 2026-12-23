# SPDX-License-Identifier: MIT
"""vLLM adapter for Inkling-2-Mini: `InklingForCausalLM(HybridAttentionForCausalLM)`.

Host sampling. One sequence by default (max_batch_size 1, MAX_SEQS=1 in serve/serve_localhost.sh):
  * prefill_forward(tokens, page_table, kv_cache, enable_trace, prompt_lens, start_pos, **_) -> torch [B, 1, V]
    (untraced and BUCKETED: prompts are right-padded to warmed lengths so no shape is first seen behind the live
    decode trace; the runner reads `tt_out[rows, -1, :]`)
  * decode = the base Generator.decode_forward over InklingModel's trace contract (tt/model.py): the step is
    captured once (trace_mode all/decode_only) and replayed with in-place refreshed inputs -> torch [B, 1, V]
  * allocate_kv_cache(_per_layer): paged K/V [max_blocks, nkv, block, hd] bf16 for every (layer, pass);
    vLLM's hybrid/full KV spec gives the block count; the loop layers get two extra caches (HF `cache_offset`).
  * get_kv_cache_spec: FullAttentionSpec for every layer (sliding layers included — correct, just not
    memory-optimal), with 8 KV heads of 128 as in the checkpoint.
  * prefix caching (INKLING_PREFIX_CACHE=1, off by default): the scheduler reuses KV blocks of a prompt prefix it
    has seen; this adapter keeps what the blocks do not hold (the convolution states at block boundaries,
    tt/seqstate.py) and serves the rest of the prompt with decode steps after restoring them. The decisions are
    in tt/prefix_cache.py; here are the capability flags, `confirm_prefix_cache_hit`, and the engine it drives.
More than one sequence (max_batch_size > 1, opt-in): tt/multi_stream.py. Every scheduler slot gets its own set of
convolution states, prefill runs through the slot's modules (`empty_slots`), and warm-up and decode go to
StreamBatch (one trace per number of active streams, `slot_remap` applied to a slot map). Not together with the
prefix cache: initialize_vllm_model refuses that combination."""
import inspect
import os
import torch
import ttnn
from models.tt_transformers.tt.generator_vllm import HybridAttentionForCausalLM, allocate_vllm_kv_cache_per_layer
from .model import InklingModel
from .model_config import InklingArgs
from .paging import real_pages
from .model import _DEBUG_INPUTS
from . import meminfo
from . import trace_handoff
from . import prefix_cache as _prefix_cache
from . import seqstate
from . import host_clock
from . import sampler_filters
from .trace_guard import describe, footprint
from .vision import serving as _vision

# Image input. Off by default: with the switch off the class is the text model it was.
_IMAGES = os.environ.get("INKLING_IMAGES", "0") == "1"
_BASES = (HybridAttentionForCausalLM,)
if _IMAGES:
    from vllm.model_executor.models.interfaces import SupportsMultiModal
    _BASES = (HybridAttentionForCausalLM, SupportsMultiModal)

# The 1M pool profile disables scheduler prefix caching. INKLING_PREFIX_CONFIRM=0 keeps the
# caching but does not declare the confirm hook (for a plugin build that refuses the declaration, e.g. with an
# executor other than uniproc): the scheduler then reuses blocks without asking, and a reused prefix without a
# kept state is answered by a full prefill.
_SCHEDULER_ROWS = int(os.getenv("INKLING_SCHEDULED_PREFILL_ROWS", "0"))
_DRAFT = os.getenv("INKLING_EXPERIMENTAL_DRAFT", "0") in ("1", "2", "3", "4", "5", "6", "7")
# Greedy decode on the device (INKLING_DEVICE_GREEDY=1, one request): the plugin samples a row on the device when
# its request is greedy (max_device_top_k=1 sends every other row to the host's sampler, and so do penalties, logprobs
# and logits processors). The decode trace of that variant ends with the softcap program's greedy form, which writes
# the token, the position and the sliding ring's metadata of the next step into the trace's inputs, so the plugin's
# asynchronous decode can submit the next step before the host has read this one (decode_input_update_contract 1).
_DEVICE_GREEDY = os.getenv("INKLING_DEVICE_GREEDY", "0") == "1"
# Request-scoped decode traces (INKLING_LONG_TRACE_EXPERIMENT=request) kept across a prefill that leaves the
# device's footprint and the long-prompt options unchanged (INKLING_KEEP_REQUEST_TRACE=1): no capture before the
# next request's first decode step (about 0.14 s, round 12).
_KEEP_REQUEST_TRACE = os.getenv("INKLING_KEEP_REQUEST_TRACE", "0") == "1"
_PREFIX = os.environ.get("INKLING_PREFIX_CACHE", "0") == "1"
_PREFIX_CONFIRM = _PREFIX and os.environ.get("INKLING_PREFIX_CONFIRM", "1") == "1"


def greedy_rows(params):
    """The plugin's device sampling parameters of a step (lists, one value per row): every row must be greedy
    (temperature 0 or top-k 1) without penalties or logprobs, which max_device_top_k=1 and the capabilities above
    ask the plugin for. Anything else is refused rather than decoded as greedy."""
    def values(name, default):
        v = getattr(params, name, default)
        return list(v) if isinstance(v, (list, tuple)) else [v]
    temperature, top_k = values("temperature", 0.0), values("top_k", 1)
    if len(top_k) < len(temperature):
        top_k = top_k * len(temperature)
    for t, k in zip(temperature, top_k):
        if t is not None and float(t) != 0.0 and (k is None or int(k) != 1):
            raise ValueError(f"Device greedy decode got a sampled row (temperature {t}, top-k {k})")
    for name, neutral in (("presence_penalty", 0.0), ("frequency_penalty", 0.0), ("repetition_penalty", 1.0)):
        if any(v is not None and float(v) != neutral for v in values(name, neutral)):
            raise ValueError(f"Device greedy decode got a {name.replace('_', ' ')}")
    if any(bool(v) for v in values("enable_log_probs", False) if v is not None):
        raise ValueError("Device greedy decode returns no logprobs")


class _RowEngine:
    """What tt/prefix_cache.py drives: this adapter's model for one sequence, with that sequence's page table row."""

    def __init__(self, adapter, page_table_row=None, kv_cache=None):
        self.adapter, self.page_table_row, self.kv_cache = adapter, page_table_row, kv_cache

    def bucket(self, n):
        return self.adapter.model_args[0].prefill_bucket(n)

    def prefill(self, tokens, n, positions):
        return self.adapter._prefill_row(tokens, n, self.page_table_row, positions)

    def step(self, token, pos):
        return self.adapter._decode_row(token, pos, self.page_table_row, self.kv_cache)

    def snapshot(self):
        return seqstate.snapshot(self.adapter.model[0])

    def restore(self, states):
        seqstate.restore(self.adapter.model[0], states)


class InklingForCausalLM(*_BASES):
    decode_input_update_contract = 1
    model_capabilities = {
        # Every layer keeps the whole context in its paged caches (FullAttentionSpec below), so a prefix's KV blocks
        # can be reused. What they do not hold are the convolution states; with INKLING_PREFIX_CACHE=1 the adapter
        # keeps those itself (tt/prefix_cache.py). Without it: no prefix reuse.
        "supports_prefix_caching": _PREFIX,
        "confirms_prefix_cache_hits": _PREFIX_CONFIRM,
        "supports_spec_decode": _DRAFT,
        "spec_requirements": ["device_propose"] if _DRAFT else [],
        "supports_async_decode": _DEVICE_GREEDY,
        "supports_sample_on_device": _DEVICE_GREEDY,    # else host sampling (logits returned as torch)
        **({"max_device_top_k": 1, "supports_device_penalties": False} if _DEVICE_GREEDY else {}),
        "supports_chunked_prefill": _SCHEDULER_ROWS > 0,
        "supports_compact_host_logits": False,
        "supports_selective_host_readback": False,
    }

    @classmethod
    def get_placeholder_str(cls, modality, i):
        """vLLM's placeholder for an image when it does not render content parts through the chat template. The
        template writes <|content_image|><|unused_200054|><|end_message|> itself (content format "openai")."""
        return "<|unused_200054|>" if modality.startswith("image") else None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._images = None
        self._spec = None
        if _DRAFT:
            from vllm_tt_plugin.model_runner import TTModelRunner
            from .mtp_sampling import install
            install(TTModelRunner)
        if _DRAFT and not self.model[0].long_context:
            from .draft_serving import SpeculativeStream
            self._spec = SpeculativeStream(self.model[0])
        self._streams = None
        self._caches_bound = False
        self._prefix = _prefix_cache.PrefixCache(block=self.model_args[0].block_size) if _PREFIX else None
        self._last_decode_trace = None                           # enable_trace of the runner's last decode call
        self._clock = host_clock.HostClock() if host_clock.enabled() else None    # INKLING_HOST_TIMING=1
        self._stacks = host_clock.stack_sampler()                                    # INKLING_HOST_STACKS=SECONDS
        if sampler_filters.install_from_env():                                       # INKLING_SAMPLER_UNBOUNDED=1
            print("[inkling] sampler: a top_k or top_p that truncates nothing is dropped before vLLM's "
                  "filter", flush=True)
        if _PREFIX:
            print(f"[inkling] prefix cache: on (states kept: up to {self._prefix.capacity}, from {self._prefix.min_tokens} tokens; "
                  f"read while generating: {self._prefix.decode_snapshots}; confirm hook declared: {_PREFIX_CONFIRM})", flush=True)

    # ---- construction -------------------------------------------------------------------------------
    @classmethod
    def initialize_vllm_model(cls, hf_config, mesh_device, max_batch_size, max_seq_len, n_layers=None,
                              tt_data_parallel=1, optimizations=None):
        assert tt_data_parallel == 1, "Inkling adapter: single chip / DP=1 only"
        assert optimizations is None, "Inkling adapter: custom optimizations are not supported"
        cfg = hf_config.to_dict() if hasattr(hf_config, "to_dict") else dict(hf_config)
        if "text_config" in cfg and "hidden_size" not in cfg:
            cfg = cfg["text_config"]
        if n_layers is not None:                                                     # debug: truncated layer stack
            cfg["num_hidden_layers"] = n_layers
            if "loop_layer_index_end" in cfg:
                cfg["loop_layer_index_end"] = min(cfg["loop_layer_index_end"], n_layers)
            if isinstance(cfg.get("loop_config"), dict):
                cfg["loop_config"] = {**cfg["loop_config"], "core_end": min(cfg["loop_config"]["core_end"], n_layers)}
        if _IMAGES and (_PREFIX or _SCHEDULER_ROWS):
            raise ValueError("Images require complete private prompts. Disable prefix caching and scheduled prefill")
        if max_batch_size > 1 and _PREFIX:
            raise ValueError("Multi-stream decode currently requires INKLING_PREFIX_CACHE=0")
        if _DEVICE_GREEDY and (max_batch_size > 1 or _PREFIX or _DRAFT
                               or os.getenv("INKLING_DECODE_LOGIT_SOFTCAP") != "1"):
            raise ValueError("INKLING_DEVICE_GREEDY=1 decodes one request (max_num_seqs 1) with the softcap program "
                             "(INKLING_DECODE_LOGIT_SOFTCAP=1), without the prefix cache and the draft")
        args = InklingArgs(cfg, mesh_device, max_seq_len=max_seq_len, block_size=64, max_batch_size=max_batch_size)
        long_context = os.getenv("INKLING_LONG_CONTEXT") == "1"
        pooled = os.getenv("INKLING_POOL_GLOBAL_KV") == "1"
        if pooled and (not long_context or max_batch_size not in (2, 4, 8, 16)
                       or os.getenv("INKLING_BAND_PAGED_KV") != "1" or os.getenv("INKLING_LONG_FUSED_SDPA") != "1"):
            raise ValueError("Pooled global KV requires compact multi-stream and fused paged prefill")
        if _SCHEDULER_ROWS:
            if (not long_context or max_batch_size not in (2, 4, 8, 16) or _SCHEDULER_ROWS not in (128, 512, 2048, 4096, 8192)
                    or max_seq_len % _SCHEDULER_ROWS or
                    int(os.getenv("INKLING_LONG_CHUNK_ROWS", "512")) != _SCHEDULER_ROWS):
                raise ValueError("Scheduled prefill requires compact slots and a native chunk "
                                 "size that evenly divides the request capacity")
        if long_context and _PREFIX:
            raise ValueError("Private long-context slots require prefix caching disabled")
        if long_context and max_batch_size > 1:
            # Private slots reserve the complete per-request limit up front.
            capacity_per_slot = {2: 32768, 4: 4096, 8: 4096, 16: 4096}.get(max_batch_size, 0)
            if pooled:
                # Only the sliding ring and recurrent history are per slot.
                # The scheduler owns a single arena for the global layers.
                capacity_per_slot = 262144
                if os.getenv("INKLING_POOL_LONG_DRAFT") == "1":
                    capacity_per_slot = 655360
                    if os.getenv("INKLING_SLIDING_BFP8") == "1" and os.getenv("INKLING_GLOBAL_VALUE_BFP8") != "1":
                        # The BFP8 sliding rings free headroom for more full attention pages.
                        # Reserve the larger prefill projection footprint for unknown formats.
                        capacity_per_slot = 753664
                        if os.getenv("INKLING_DENSE_STREAM_FORMAT") == "q=bfp4,k=bfp4,v=bfp4,out=bfp8":
                            capacity_per_slot = 770048
                        if os.getenv("INKLING_GLOBAL_KEY_BFP4") == "1":
                            capacity_per_slot = 1048576
            if max_seq_len > capacity_per_slot or os.getenv("INKLING_LONG_PRECISION") != "compact":
                raise ValueError(f"Compact {max_batch_size}-slot limit is {capacity_per_slot} tokens per request")
            if _DRAFT and os.getenv("INKLING_PACKED_MTP") != "1":
                raise ValueError("Concurrent MTP requires packed verification")
            if _DRAFT and pooled:
                if (max_batch_size != 16 or os.environ["INKLING_EXPERIMENTAL_DRAFT"] not in ("1", "3", "7")
                        or os.environ["INKLING_EXPERIMENTAL_DRAFT"] != os.getenv("INKLING_POOL_SOLO", "1")
                        or int(os.getenv("INKLING_LONG_CHUNK_ROWS", "512")) > 8192):
                    raise ValueError("Pooled MTP needs 16 slots, the configured solo width and chunks up to 8192")
            elif _DRAFT:
                if max_seq_len > 4096:
                    raise ValueError("Private packed MTP needs slots of up to 4096 tokens")
                if _SCHEDULER_ROWS and (max_batch_size != 16 or max_seq_len != 4096
                        or _SCHEDULER_ROWS != 512 or os.environ["INKLING_EXPERIMENTAL_DRAFT"] != "1"):
                    raise ValueError("Scheduled MTP requires 16 slots of 4096 tokens, 512-row chunks and one proposal")
            use_reserve = (_DRAFT and (pooled or os.getenv("INKLING_PROMPT_LANE") == "1")
                           and trace_handoff.MODE == "reserve")
            if trace_handoff.MODE not in (None, "eager", "request") and not use_reserve:
                raise ValueError("Compact multi-slot decode supports eager or request-scoped traces")
        chunk_limit = min(16384 if os.getenv("INKLING_WIDE_PREFILL") == "1" else 2048, max_seq_len) if long_context else max_seq_len
        if long_context:
            chunk_rows = int(os.getenv("INKLING_LONG_CHUNK_ROWS", "512"))
            if chunk_rows not in (512, 1024, 2048, 4096, 8192, 16384) or (chunk_rows>2048 and os.getenv("INKLING_WIDE_PREFILL") != "1"):
                raise ValueError("Long prefill chunks above 2048 require the wide prefill profile")
            args.set_long_prefill_buckets(chunk_rows, chunk_limit)              # INKLING_PREFILL_BUCKETS adds lengths
        args.disable_batched_prefill = True
        args.optimizations = None
        args.max_prefill_chunk_size = max_seq_len
        args.is_llama_vision = False
        args.dim = args.hidden_size
        if not long_context and os.getenv("INKLING_TRACE_CHUNK_PREFILL") == "1":
            independent = (os.getenv("INKLING_BOUNDED_ATTENTION") == "1" and
                           os.getenv("INKLING_DIRECT_PREFILL_BIAS") == "1")
            if chunk_limit > 2048 or not independent:
                raise ValueError("Chunk traces require bounded attention and at most 2048 context tokens")
            lengths = {min(128, chunk_limit), chunk_limit}
            if os.getenv("INKLING_FAST_PREFILL") == "1" and max_seq_len >= 512:
                lengths.add(512)
            if os.environ.get("INKLING_PREFILL_TRACE_BUCKETS"):
                lengths = {int(s) for s in os.environ["INKLING_PREFILL_TRACE_BUCKETS"].split(",")}
                lengths.add(chunk_limit)
            if any(n <= 0 or n > chunk_limit or n % 32 for n in lengths):
                raise ValueError(f"Trace bucket lengths must be multiples of 32 within the configured context: {lengths}")
            args.prefill_buckets = sorted(lengths)
        args.trace_prefill_supported_seq_lens = []                        # prefill stays untraced
        args.get_warmup_prefill_supported_seq_lens = lambda: list(args.prefill_buckets)   # compiled before the decode capture
        ckpt_dir = getattr(hf_config, "_name_or_path", None)
        model = InklingModel.from_checkpoint(args, mesh_device, ckpt_dir, keymap_json=None,
                                            tensor_cache_path=None)
        meminfo.report(mesh_device, "after the weights")
        adapter = cls([model], [args], mesh_device)
        # vLLM sizes its sampler by the config's vocab_size (201,024, padded); the model's head has the tokenizer's
        # 200,058 rows (unpadded_vocab_size). See _vllm_width.
        if _IMAGES:
            adapter._images = cls._load_vision(ckpt_dir)
        adapter.vllm_vocab = int(cfg.get("vocab_size") or 0)
        return adapter

    @staticmethod
    def _load_vision(ckpt_dir):
        """The host vision tower in checkpoint precision and the store of its rows per image."""
        import time
        from .vision.tower import VisionTower
        from .weights import InklingCheckpoint
        t0 = time.time()
        tower = VisionTower.from_checkpoint(InklingCheckpoint(ckpt_dir))
        threads = int(os.environ.get("INKLING_VISION_THREADS", "0"))
        if threads:
            torch.set_num_threads(threads)
        print(f"[inkling] images: on (vision tower on the host: {len(tower.layers)} layers of {tower.hidden}, "
              f"{tower.pixels_per_token}x{tower.pixels_per_token} pixels per token, {torch.get_num_threads()} threads, "
              f"loaded in {time.time() - t0:.1f} s)", flush=True)
        return _vision.ImageStore(tower, capacity_bytes=int(os.environ.get("INKLING_IMAGE_STORE_MB", "512")) << 20,
                                  log=lambda line: print(f"[inkling] {line}", flush=True))

    @property
    def cache_path(self):
        return None

    @classmethod
    def get_max_tokens_all_users(cls, model_name="", num_devices=1, tt_data_parallel=1, **kwargs):
        """KV blocks are sized for this many tokens (the runner adds one block per batch row): every (layer, pass)
        cache is allocated on the card, so this must follow max_model_len — the 4096 default cost ~300 MB of DRAM
        the prefill needs."""
        per_request = int(kwargs.get("max_model_len", kwargs.get("max_seq_len", 4096)))
        return per_request if os.getenv("INKLING_POOL_GLOBAL_KV") == "1" else per_request * int(kwargs.get("max_num_seqs", 1))

    @classmethod
    def get_kv_cache_spec(cls, vllm_config):
        from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
        from vllm.v1.kv_cache_interface import FullAttentionSpec
        mc, cc = vllm_config.model_config, vllm_config.cache_config
        hf = mc.hf_config
        cfg = hf.to_dict() if hasattr(hf, "to_dict") else dict(hf)
        if "text_config" in cfg and "num_key_value_heads" not in cfg:
            cfg = cfg["text_config"]
        n_layers = int(cfg["num_hidden_layers"])
        dtype = mc.dtype if cc.cache_dtype == "auto" else STR_DTYPE_TO_TORCH_DTYPE[cc.cache_dtype]
        spec = FullAttentionSpec(block_size=cc.block_size, num_kv_heads=int(cfg["num_key_value_heads"]),
                                head_size=int(cfg["head_dim"]), dtype=dtype)
        return {f"model.layers.{i}.self_attn": spec for i in range(n_layers)}

    # ---- caches -------------------------------------------------------------------------------------
    def allocate_kv_cache_per_layer(self, per_layer_specs):
        shape = tuple(per_layer_specs[0][0])                   # [max_blocks, nkv, block, hd] from vLLM's spec
        return self._allocate(shape)

    def allocate_kv_cache(self, kv_cache_shape, dtype, num_layers):
        return self._allocate(tuple(kv_cache_shape))

    def _allocate(self, shape):
        args = self.model_args[0]
        max_blocks, block = int(shape[0]), int(shape[2])
        assert block == args.block_size, f"block size {block} != {args.block_size}"
        if self.model[0].long_context:
            # vLLM reserves an extra sentinel page. Private single-slot pages are indexed from zero.
            logical_blocks = (args.max_seq_len + block - 1) // block
            if logical_blocks > max_blocks:
                raise ValueError("Scheduler capacity is smaller than the declared context")
            if not self.model[0].pool_global:
                max_blocks = logical_blocks
        elif args.max_batch_size == 1:
            args.max_seq_len = max_blocks * block
        out = []
        for m in self.model:
            m.allocate_kv_cache(block, max_blocks)
            # vLLM/Generator convention: [dp][layer][k_or_v] (get_block_size reads [0][0].shape[2]). Loop layers own
            # one cache per pass internally; pass 0's handles stand in here (the model binds all of them itself).
            out.append([[per_layer[0][0], per_layer[0][1]] for per_layer in m.kv_caches])
        if args.max_batch_size > 1:
            from .multi_stream import StreamBatch
            self._streams = StreamBatch(self.model[0], args.max_batch_size)
            self._streams.out_width = getattr(self, "vllm_vocab", 0)   # rows as wide as vLLM's (see _vllm_width)
        if _DRAFT and self.model[0].long_context:
            # Fixed input buffers need the final sliding ring and page table from allocate_kv_cache.
            from .draft_serving import CompactSpeculativeStream, PackedSpeculativeStream
            k = int(os.environ["INKLING_EXPERIMENTAL_DRAFT"])
            self._spec = (CompactSpeculativeStream(self.model[0], k) if self._streams is None
                          else PackedSpeculativeStream(self._streams, k))
        self._pool_prefix_ready = False
        self._pool_prefix = None
        if os.getenv("INKLING_POOL_PREFIX_ROWS", "0") != "0":
            from .pool_prefix import PoolPrefix, capacity_for
            requested = capacity_for(int(os.environ["INKLING_POOL_PREFIX_ROWS"]),
                                     chunk=args.prefill_buckets[-1], context=args.max_seq_len,
                                     pooled=getattr(self.model[0], "pool_global", False),
                                     packed=self._streams is not None and hasattr(self._spec, "engine"),
                                     scheduled=bool(_SCHEDULER_ROWS), images=_IMAGES)
            self._pool_prefix = PoolPrefix(self._spec, requested)
        pool_replay = os.getenv("INKLING_POOL_REPLAY")
        if pool_replay in ("1", "short"):
            from .prompt_lane import PoolPromptLane
            self._prompt_lane = PoolPromptLane(
                self.model[0], short_only=pool_replay == "short",
                continuation=os.getenv("INKLING_POOL_TAIL_REPLAY") == "1")
            self._prompt_lane.compile()
        elif os.getenv("INKLING_PROMPT_LANE") == "1":
            from .prompt_lane import PromptLane, eligible, lane_shape, whole_prompt
            if eligible(self.model[0], args.max_batch_size) and (self._streams is not None or self._spec is not None):
                shape = lane_shape(args.prefill_buckets[-1], args.max_seq_len,
                                   whole=whole_prompt(self.model[0], args.max_batch_size))
                self._prompt_lane = PromptLane(self.model[0], *shape, taps=self._spec is not None,
                                               private=self._streams is not None)
                self._prompt_lane.compile()
        if os.getenv("INKLING_PRIVATE_PREFILL_TRACE") == "1":
            from .private_prefill import PrivatePrefill, lengths
            sizes = lengths(self.model[0], args.max_batch_size)
            if sizes:
                self._private_prefill = PrivatePrefill(self.model[0], sizes, taps=self._spec is not None)
                self._private_prefill.deferred = self._spec is not None
        self._caches_bound = True
        meminfo.report(self.mesh_device, f"after the KV cache ({max_blocks} blocks of {block} tokens)")
        return out

    # ---- forwards -----------------------------------------------------------------------------------
    def _dev_tokens(self, t):
        t = t.to(torch.int32).reshape(-1).contiguous()
        return ttnn.from_torch(t, device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)

    def _dev_i32(self, t):
        return ttnn.from_torch(t.to(torch.int32).contiguous(), device=self.mesh_device, dtype=ttnn.int32,
                              layout=ttnn.ROW_MAJOR_LAYOUT)

    def prefill_forward(self, tokens, page_table=None, kv_cache=None, enable_trace=False, prompt_lens=None,
                       start_pos=None, page_tables_per_layer=None, empty_slots=None, **mm):
        """Untraced, bucketed: the prompt is right-padded to the next warmed length (same shapes as the warmup, so
        no persistent tensor is allocated behind the live decode trace); logits come from the last REAL row.
        Page table for the cache fill: pages that hold no real token get the kernel's skip sentinel (-1 =
        SKIP_PAGE_TABLE_ENTRY in writer_fill_cache_interleaved.cpp), so paged_fill_cache never writes them and no
        shape depends on the prompt length. (They used to be redirected to the request's last real block:
        paged_fill_cache writes page i to page_table[i] at the SAME intra-block offset, so the pad rows of those
        pages overwrote the real K/V of the last real page -- for every prompt with ceil(n/64) < S_bucket/64,
        i.e. 257..320, 385..448, 513..704, 769..960, 1025..1472 and 1537..1984 tokens at max_seq_len 2048;
        verified with padded cache fills. Builds without the sentinel need the
        fill_rows slice instead, see tt/paging.py.)"""
        kept = None
        if self._streams is not None and self.model[0].long_context:
            if getattr(self, "_spec", None) is not None:
                self._spec.begin_prefill()
            self._streams.start_prefill()
        elif trace_handoff.MODE == "request" and self.model[0].long_context:
            # Continuation prefill can load new persistent device programs. Keep their
            # allocations outside the scratch addresses embedded in any live decode trace.
            # Both variants: logits for the host's sampler, and the greedy token (INKLING_DEVICE_GREEDY).
            # INKLING_KEEP_REQUEST_TRACE: the traces stay unless the prefill changed the device's footprint or the
            # options the traces were captured with (_after_request_prefill).
            live = [key for key in (False, True) if self.trace_ids_decode.get(key)]
            before = footprint(self.mesh_device) if live and _KEEP_REQUEST_TRACE else None
            if before is not None:
                kept = (before, self._decode_options())
            else:
                self._release_decode_traces(live)
        tokens = tokens[0] if isinstance(tokens, list) else tokens
        page_table = page_table[0] if isinstance(page_table, list) else page_table
        pt_all = torch.as_tensor(page_table, dtype=torch.int32)
        B = tokens.shape[0]
        scheduled = _SCHEDULER_ROWS > 0 and start_pos is not None
        if scheduled:
            if empty_slots is None or prompt_lens is None:
                raise ValueError("Scheduled compact prefill requires request slots and prompt end positions")
            starts = [int(x) for x in start_pos]
            ends = [int(x) for x in prompt_lens]
            alignment = _SCHEDULER_ROWS
            if busy := int(os.getenv("INKLING_BUSY_PREFILL_ROWS", "0")):
                from .prefill_buckets import scheduler_alignment
                alignment = scheduler_alignment(_SCHEDULER_ROWS, busy)
            for start, end in zip(starts, ends):
                if (start < 0 or start % alignment or not start < end <= start + _SCHEDULER_ROWS
                        or end > tokens.shape[-1]):
                    raise ValueError(f"Invalid scheduled prefill range [{start}, {end})")
            layout, progress = self._streams.plan_prefill(
                [int(i) for i in empty_slots], pt_all.reshape(B, -1)[:, 0].tolist(), starts, ends)
        rows, prefilled = [], []
        from contextlib import nullcontext
        engine = getattr(getattr(self, "_spec", None), "engine", None)
        try:
            with engine.prefill_guard() if engine is not None else nullcontext():
                self._prefill_rows(rows, prefilled, tokens, B, pt_all, prompt_lens, start_pos, kv_cache, empty_slots,
                                   scheduled, starts if scheduled else None, layout if scheduled else None, mm)
        except BaseException:
            if self._streams is not None and self.model[0].long_context:
                self._streams.end_prefill(prefilled, failed=True)
            if kept is not None:
                self._release_decode_traces([key for key in (False, True) if self.trace_ids_decode.get(key)])
            raise
        if self._streams is not None and self.model[0].long_context:
            self._streams.end_prefill(prefilled)
        if kept is not None:
            self._after_request_prefill(*kept)
        if scheduled:
            self._streams.layout, self._streams.prefill_progress = layout, progress
            if trace_handoff.MARKERS:
                print(f"[inkling:scheduled] prefill_complete first_blocks={pt_all.reshape(B,-1)[:,0].tolist()} "
                      f"start={starts} end={ends}", flush=True)
        self.mode = "PREFILL"
        return self._vllm_width(torch.stack(rows).unsqueeze(1))                     # [B, 1, vLLM's V]

    def _release_decode_traces(self, keys):
        """Release the decode traces of these variants (False: logits, True: the greedy token); the next decode of
        a variant captures it again without a compile pass (_decode_call)."""
        if keys:
            ttnn.synchronize_device(self.mesh_device)
        for key in keys:
            for lane, trace_id in self.trace_ids_decode[key].items():
                ttnn.release_trace(self.model_args[lane].mesh_device, trace_id)
            self.trace_ids_decode[key] = None
            self.trace_inputs_decode[key] = None
            self.trace_output_decode[key] = None
        self._recapture_long_decode = set(getattr(self, "_recapture_long_decode", None) or ()) | set(keys)

    def _decode_options(self):
        """What a decode trace is captured with that a prefill may change (the long-prompt options, model.py)."""
        model = self.model[0]
        return (getattr(model, "_wide_global_handoff", False), getattr(model, "_far_mask_handoff", False))

    def _after_request_prefill(self, before, options):
        """INKLING_KEEP_REQUEST_TRACE, after a prefill beside live request-scoped decode traces: they stay if the
        prefill kept nothing on the device and left the options alone (tt/trace_guard.py); else they go now, before
        their next replay could write over what the prefill kept."""
        live = [key for key in (False, True) if self.trace_ids_decode.get(key)]
        after = footprint(self.mesh_device)
        counts = self._request_trace_counts = getattr(self, "_request_trace_counts", None) or {"kept": 0, "released": 0}
        if after == before and self._decode_options() == options:
            counts["kept"] += 1
            return
        counts["released"] += 1
        reason = describe(before, after) if after != before else "the long-prompt options changed"
        print(f"[inkling] decode traces released after a prefill ({reason}); kept after "
              f"{counts['kept']} of {counts['kept'] + counts['released']} prefills", flush=True)
        self._release_decode_traces(live)

    def _prefill_rows(self, rows, prefilled, tokens, B, pt_all, prompt_lens, start_pos, kv_cache, empty_slots,
                      scheduled, starts, layout, mm=None):
        """The rows of prefill_forward; `prefilled` collects the physical slots written (StreamBatch.end_prefill)."""
        for r in range(B):
            n = int(prompt_lens[r]) if prompt_lens is not None else int(tokens.shape[-1])
            if start_pos is not None:
                if self.model[0].long_context and not scheduled and int(start_pos[r]) != 0:
                    raise ValueError("Private long-context prefill needs the complete prompt from position zero")
                n = min(n, int(tokens.shape[-1]))
            pt_row = pt_all.reshape(B, -1)[r]
            if self._prefix is not None and start_pos is not None and B == 1:
                # The runner's prefill. start_pos[r] > 0: the scheduler reused that many tokens' KV blocks (a
                # prefix-cache hit). The cache serves it from kept states or, without one, by a full prefill.
                row = self._prefix.prefill(_RowEngine(self, pt_row, kv_cache), tokens[r], int(start_pos[r]), n)
            else:
                if self._prefix is not None:                     # a prefill the cache does not see (warm-up sweep):
                    self._prefix.tracker.reset()                 # the device state is no tracked sequence's any more
                model = self.model[0]
                if self._streams is not None:
                    slot = r if empty_slots is None else int(empty_slots[r])
                    physical = layout[slot] if scheduled else self._streams.layout[slot]
                    model = self._streams.slots[physical]
                    prefilled.append(physical)
                if scheduled:
                    start = starts[r]
                    row, _ = self._prefill_row(tokens[r, start:n], n-start, pt_row, model=model, offset=start)
                else:
                    image_options = {}
                    if _IMAGES and mm:
                        images = (_vision.NoImages(self._images.tower.out_width) if mm.get("_warm_images") else
                                  _vision.request_images(mm, r, tokens[r][:n]))
                        if images is not None:
                            image_options["images"] = images
                    row, _ = self._prefill_row(tokens[r], n, pt_row, model=model, **image_options)
            rows.append(row)

    def inkling_anchor_logits(self, rows):
        from .mtp_sampling import anchor_logits
        return anchor_logits(self, rows)

    def _vllm_width(self, out):
        """Logits as vLLM expects them: as wide as the config's vocab_size, the padding columns -inf (as in
        Hugging Face's padded heads). With the model's narrower rows, vLLM's default top-k (its vocabulary size)
        cut at a negative index and stopped the engine on every sampled request. A tuple keeps its other items."""
        width = getattr(self, "vllm_vocab", 0)
        logits = out[0] if isinstance(out, tuple) else out
        if not isinstance(logits, torch.Tensor) or not 0 < logits.shape[-1] < width:
            return out
        if os.getenv("INKLING_HOST_LOGITS_BUFFER", "1") == "0" or logits.dtype != torch.float32:
            logits = torch.nn.functional.pad(logits, (0, width - logits.shape[-1]), value=float("-inf"))
        else:
            # Two kept buffers in turn (a caller may still hold the previous step's), padding written once.
            shape = (*logits.shape[:-1], width)
            kept = getattr(self, "_wide_logits", None)
            if kept is None or kept[0].shape != shape:
                kept = [torch.full(shape, float("-inf"), dtype=torch.float32) for _ in range(2)]
                self._wide_logits, self._wide_turn = kept, 0
            self._wide_turn ^= 1
            buffer = kept[self._wide_turn]
            buffer[..., :logits.shape[-1]] = logits
            logits = buffer
        return (logits, *out[1:]) if isinstance(out, tuple) else logits

    def _prefill_row(self, tokens, n, pt_row, positions=(), model=None, offset=0, images=None):
        """Full prefill of tokens[0:n] with this row's page table. Returns (logits of the last real position [V],
        {position: convolution states} for the positions asked for, see seqstate.Capture)."""
        model, args = model if model is not None else self.model[0], self.model_args[0]
        # Only a lane with dynamic splice inputs can replay pixels. Keep
        # image warmup eager so that fallback chunks are compiled too.
        page_map_options = {}
        pooled = getattr(model, "pool_global", False)
        if model.long_context:
            if positions:
                raise ValueError("Private sequence cache cannot restore shared prefixes")
            if pooled:
                from .kernels.band_sdpa.page_map import device_map
                live_pages = real_pages(offset + n, args.block_size)
                if pt_row.numel() < live_pages or (pt_row[:live_pages] < 0).any():
                    raise ValueError("Incomplete scheduler page table for prefill continuation")
                pt_row = pt_row[:live_pages]
            else:
                pt_row = torch.arange(model.max_num_blocks, dtype=torch.int32)
            chunk = args.prefill_buckets[-1]
            replayed = ()
            lane = getattr(self, "_prompt_lane", None)
            if (pooled and images is None and chunk == 8192 and getattr(lane, "continuation", False)
                    and getattr(self, "_pool_prefix", None) is None):
                from .prefill_buckets import pooled_tail_start
                split = pooled_tail_start(n, chunk)
                if (split == 4096 and not offset and n <= 4224 and not trace_handoff.MARKERS
                        and (0, 4224) in getattr(lane, "records", {})):
                    replayed = lane.first_chunk(torch.as_tensor(tokens[:n], dtype=torch.int32), pt_row, model)
                if split is not None and not replayed:
                    # The first call ends at a 4K boundary. Consume its
                    # draft taps and update the same slot before replaying
                    # a tail. Both children are terminal for this split.
                    self._prefill_row(tokens[:split], split, pt_row, model=model, offset=offset)
                    return self._prefill_row(tokens[split:n], n-split, pt_row, model=model, offset=offset+split)
            if images is not None and (not images.spans or not getattr(lane, "image_inputs", None) or offset):
                lane = None
            image_rows = None
            if images is not None and images.spans and (lane is not None or n > chunk or offset):
                from .vision import prompt as image_prompt
                image_prompt.check_spans(n, images.spans)
                image_rows = images.rows(self._images)
            prefix_plan = None
            skip = 0
            if pooled:
                if (getattr(self, "_pool_prefix_ready", False) and self._pool_prefix is not None
                        and not offset and n > chunk and images is None and not trace_handoff.MARKERS):
                    prefix_plan = self._pool_prefix.begin(model, tokens[:n], pt_row)
                    skip = prefix_plan.reuse
                if not skip and not replayed and lane is not None and images is None and not trace_handoff.MARKERS:
                    if not offset:
                        ids = torch.as_tensor(tokens[:min(n, chunk)], dtype=torch.int32)
                        replayed = lane.first_chunk(ids, pt_row, model)
                    elif (offset == 4096 and n <= 2048) or (offset % 8192 == 0 and n <= 512):
                        ids = torch.as_tensor(tokens[:n], dtype=torch.int32)
                        replayed = lane.replay(ids, pt_row, model, start=offset)
                if not replayed or n > chunk:
                    page_map_options["global_page_map"] = device_map(pt_row, model.max_num_blocks, model.mesh_device)
            if (lane is not None and not pooled and (n >= chunk or getattr(lane, "padded", False))
                    and not trace_handoff.MARKERS and (self._streams is not None or
                    (not offset and (n > chunk or (n == chunk and chunk > 1024))))):
                replayed = lane.maybe_run(torch.as_tensor(tokens[:n], dtype=torch.int32), model, offset,
                                          image_data=(images.spans, image_rows) if image_rows is not None else None)
            if offset or n > chunk or replayed:
                progress = os.getenv("INKLING_CONTEXT_PROGRESS") == "1"
                consumed = skip
                for prepared in replayed:
                    # A large bucket can end on the previous 512-row
                    # boundary, with a separate small final replay. Advance
                    # the draft state and the lookup index by live rows.
                    real = getattr(prepared, "real_rows", min(chunk, n-consumed))
                    if not 0 < real <= min(chunk, n-consumed):
                        raise ValueError("Invalid number of replayed prompt tokens")
                    start = offset + consumed
                    stop = consumed + real
                    if self._spec is None:
                        logits = prepared[0]
                    elif self._streams is None:
                        logits = self._spec.prefill(tokens[consumed:stop], None, real, None,
                                                    start=start, prepared=prepared)
                    else:
                        # The replay produced device taps. When phrase
                        # proposals are enabled, the per-slot index also
                        # needs the original host tokens of this chunk.
                        offered = (torch.as_tensor(tokens[consumed:stop], dtype=torch.int32)
                                   if getattr(getattr(self._spec, "engine", None), "match", 0) else None)
                        logits = self._spec.prefill_slot(model, offered, None, real,
                                                        start=start, prepared=prepared)
                    consumed = stop
                    if prefix_plan and stop == prefix_plan.save:
                        self._pool_prefix.capture(model, tokens[:n], pt_row, stop)
                for first in range(consumed, n, chunk):
                    start = offset + first
                    count = min(chunk, n - first)
                    size = args.prefill_bucket(count)
                    ids = torch.as_tensor(tokens[first:first+count], dtype=torch.int32)
                    ids = torch.nn.functional.pad(ids, (0, size-count))
                    pages = pt_row[start // args.block_size:(start + size + args.block_size-1) // args.block_size]
                    expected_pages = real_pages(size, args.block_size)
                    if pooled and len(pages) < expected_pages:
                        pages = torch.nn.functional.pad(pages, (0, expected_pages - len(pages)), value=-1)
                    if trace_handoff.MARKERS:
                        trace_handoff.chunk("submit", self, start, count, pages)
                    image_options = {}
                    if image_rows is not None:
                        chunk_image = image_prompt.chunk_images(images.spans, image_rows, first, count, size)
                        if chunk_image is not None:
                            image_options["image"] = chunk_image
                    token_input, table_input = self._dev_tokens(ids), self._dev_i32(pages.reshape(1, -1))
                    if getattr(self, "_spec", None) is not None and self._streams is not None:
                        logits = self._spec.prefill_slot(model, token_input, table_input, count, start=start,
                                                         **page_map_options, **image_options)
                    elif getattr(self, "_spec", None) is not None:
                        logits = self._spec.prefill(token_input, table_input, count, None, start=start, **image_options)
                    else:
                        logits = model.prefill(token_input, table_input, n_real=count, start=start, **page_map_options, **image_options)
                    if prefix_plan and start+count == prefix_plan.save:
                        self._pool_prefix.capture(model, tokens[:n], pt_row, start+count)
                    if trace_handoff.MARKERS:
                        trace_handoff.chunk("queued", self, start, count, pages)
                    ttnn.synchronize_device(model.mesh_device)
                    if trace_handoff.MARKERS:
                        trace_handoff.chunk("complete", self, start, count, pages)
                    if progress and ((start+count) % 8192 == 0 or start+count == offset+n):
                        print(f"[inkling] long prefill {start+count}/{offset+n} tokens", flush=True)
                row = ttnn.to_torch(logits)[0, 0, 0]
                if trace_handoff.STATE:
                    trace_handoff.state(model, "prefill", offset+n-1, row)
                    self._handoff_decode_position = offset+n
                return row, {}
        S = args.prefill_bucket(n)
        toks = torch.as_tensor(tokens[:n], dtype=torch.int32)
        if S != n:
            toks = torch.nn.functional.pad(toks, (0, S - n))
        nb_S, nb_real = -(-S // args.block_size), real_pages(n, args.block_size)
        pt = pt_row[:nb_S].clone()
        if pooled and len(pt) < nb_S:
            pt = torch.nn.functional.pad(pt, (0, nb_S - len(pt)), value=-1)
        if nb_S > nb_real:
            pt[nb_real:] = -1                                    # pad-only pages: the fill kernel skips them (sentinel)
        if _DEBUG_INPUTS:
            print(f"[inkling:prefill-in] n={n} S={S} pt {pt[:6].tolist()} states at {list(positions)}", flush=True)
        capture = seqstate.Capture(positions) if len(positions) else None
        replay = getattr(self, "_chunk_prefill_replay", None)
        cache = getattr(self, "_private_prefill", None)
        image_options = {} if images is None else {"image": images.splice(self._images, n, S)}
        prepared = (cache.maybe_run(toks, pt, n) if images is None and cache is not None and cache.model is model
                    and not offset and capture is None and self._streams is None else None)
        if prepared is not None:
            logits = (self._spec.prefill(toks, None, n, None, prepared=prepared)
                      if self._spec is not None else prepared[0])
        elif getattr(self, "_spec", None) is not None and self._streams is not None:
            logits = self._spec.prefill_slot(model, self._dev_tokens(toks), self._dev_i32(pt.reshape(1,-1)), n,
                                             **page_map_options, **image_options)
        elif getattr(self, "_spec", None) is not None:
            logits = self._spec.prefill(self._dev_tokens(toks), self._dev_i32(pt.reshape(1,-1)), n, capture, **image_options)
        elif images is None and replay is not None and replay.ready and capture is None:
            logits = replay.run(toks, pt, n, model)
        else:
            logits = model.prefill(self._dev_tokens(toks), self._dev_i32(pt.reshape(1, -1)), n_real=n, capture=capture, **page_map_options, **image_options)   # [1,1,1,V]
        row = ttnn.to_torch(logits)[0, 0, 0]                                         # [V] last real position
        return row, (capture.read(model) if capture is not None else {})

    def _decode_row(self, token, pos, pt_row, kv_cache):
        """One decode step for the prefix cache (a prompt token after a restored prefix): the base Generator's
        step, traced if the runner's steps are, with the logits read back. Returns [V]."""
        base = super(HybridAttentionForCausalLM, self).decode_forward
        if not hasattr(self, "_decode_params"):
            self._decode_params = set(inspect.signature(base).parameters)
        flags = dict(reload_inputs=True, reload_page_table=True, reload_sampling_params=False, reset_sampling_state=False)
        out = base(torch.tensor([[int(token)]], dtype=torch.int32), torch.tensor([int(pos)], dtype=torch.int32),
                   page_table=pt_row.reshape(1, -1), kv_cache=kv_cache, enable_trace=self._decode_traced(),
                   read_from_device=True, **{k: v for k, v in flags.items() if k in self._decode_params})
        logits = out[0] if isinstance(out, (tuple, list)) else out                    # (logits [1,1,V], logprobs)
        return torch.as_tensor(logits).reshape(-1).to(torch.float32)

    def _decode_traced(self):
        """Whether decode steps run as a trace: what the runner last asked for, else whether a trace exists."""
        if self._last_decode_trace is not None:
            return self._last_decode_trace
        ids = getattr(self, "trace_ids_decode", None)
        return bool(ids) and any(bool(v) for v in (ids.values() if hasattr(ids, "values") else ids))

    def confirm_prefix_cache_hit(self, token_ids, mm_items, num_computed_tokens):
        """The plugin's question before it commits a prefix-cache hit: of the `num_computed_tokens` tokens whose KV
        blocks the scheduler can reuse, how many will this adapter serve (0 = none; the scheduler floors the answer
        to its block size and trims the hit). Pure: a request may be asked several times and may never run."""
        if self._prefix is None:
            return 0
        try:
            return self._prefix.confirm(token_ids, int(num_computed_tokens), self.model_args[0].prefill_bucket)
        except Exception as e:  # noqa: BLE001  (never fail the scheduler: no hit is always a valid answer)
            self._prefix.disable(f"confirm failed ({type(e).__name__}: {str(e)[:120]})")
            return 0

    def _prime_pooled_bands(self, args):
        """Prime long target programs before any user state or decode traces.

        The previous warm-up initialized the local ring and convolutions.
        Global history can be read from the permanent zero page. Assign
        unique writable pages to this throwaway chunk only. The regular
        sweep immediately follows with a fresh prompt at position zero.
        """
        from .prefill_buckets import pooled_bands
        from .kernels.band_sdpa.page_map import device_map
        plan = pooled_bands(
            args.prefill_buckets, args.max_seq_len, args.text_config.log_scaling_n_floor,
            segmented=int(os.getenv("INKLING_PREFILL_SUM_BLOCKS","0")) > 0)
        if not plan:
            return
        model = self._streams.slots[0]
        print(f"[inkling] warming pooled attention bands {plan}", flush=True)
        for start, sizes in plan:
            for size in sizes:
                pages = torch.arange(size // args.block_size, dtype=torch.int32)
                prior = torch.nn.functional.pad(pages, (start // args.block_size, 0), value=-1)
                page_map = device_map(prior, model.max_num_blocks, model.mesh_device)
                model.prefill(self._dev_tokens(torch.zeros(size, dtype=torch.int32)),
                              self._dev_i32(pages.reshape(1, -1)), n_real=size,
                              start=start, taps=[], global_page_map=page_map)
                ttnn.synchronize_device(model.mesh_device)

    def prefill_forward_text(self, tokens, page_table=None, kv_cache=None, enable_trace=False, prompt_lens=None, **_):
        """Generator's own prefill entry (used by the eager prefill warmup sweep over the buckets): the adapter owns
        the prefill, so it is the same bucketed path as the runner's prefill_forward."""
        # Warm the short continuation too. It has a different convolution
        # history and attention programs than an initial 128-row bucket.
        # Warm it before normal prefill so the runner still sees the requested
        # warm-up length and state. This runs before the verification capture.
        example = tokens[0] if isinstance(tokens, list) else tokens
        if (os.getenv("INKLING_MTP_EAGER_TAIL") == "1" and self._streams is not None
                and self._spec is not None and self.model[0].long_context
                and not self.model[0].pool_global and example.shape[-1] == 512
                and self.model_args[0].prefill_buckets[-1] == 512 and self.model_args[0].max_seq_len > 1024):
            # Multi-image prompts commonly span a full continuation and
            # a short final chunk. Exercise both before capturing MTP.
            sizes = (640, 1664) if _IMAGES and self.model_args[0].max_seq_len >= 1664 else (640,)
            if os.getenv("INKLING_MTP_PRIME_CHUNKS") == "1":
                from .prefill_buckets import continuation_prompts
                sizes = continuation_prompts(self.model_args[0].max_seq_len)
            for warm in sizes:
                self.prefill_forward(torch.zeros((1, warm), dtype=torch.int32),
                                     page_table=torch.arange((warm + 63) // 64, dtype=torch.int32)[None, :],
                                     prompt_lens=[warm], _warm_images=_IMAGES)
        if (self._streams is not None and self._spec is not None and self.model[0].pool_global
                and os.getenv("INKLING_MTP_PRIME_CHUNKS") == "1"
                and example.shape[-1] == self.model_args[0].prefill_buckets[-1]):
            from .prefill_buckets import pooled_continuations
            args = self.model_args[0]
            sizes = pooled_continuations(args.prefill_buckets, args.max_seq_len)
            print(f"[inkling] warming pooled continuations {sizes}", flush=True)
            for warm in sizes:
                self.prefill_forward(torch.zeros((1, warm), dtype=torch.int32),
                                     page_table=torch.arange((warm + 63) // 64, dtype=torch.int32)[None, :],
                                     prompt_lens=[warm])
            if os.getenv("INKLING_MTP_PRIME_BANDS") == "1":
                self._prime_pooled_bands(args)
        if _IMAGES:
            # Compile the extra embedding operations before decode capture.
            self.prefill_forward(tokens, page_table=page_table, kv_cache=kv_cache, enable_trace=enable_trace,
                                 prompt_lens=prompt_lens, _warm_images=True)
        return self.prefill_forward(tokens, page_table=page_table, kv_cache=kv_cache, enable_trace=enable_trace,
                                    prompt_lens=prompt_lens)

    # decode: HybridAttentionForCausalLM.decode_forward only exists to route per-layer page tables and raises
    # NotImplementedError; this model has ONE full-attention KV group (get_kv_cache_spec), so every layer reads the
    # same page_table and the Generator implementation applies as is. It drives InklingModel's trace contract
    # (prepare_decode_inputs_host -> copy_host_to_device -> ttnn_decode_forward -> process_output_decode); the
    # runner passes reload_inputs=True on every host-sampled step, so a traced replay always sees the new token.
    def warmup_model_decode(self, *args, enable_trace=False, **kwargs):
        if trace_handoff.MODE == "reserve":
            enable_trace = False
        replay = getattr(self, "_chunk_prefill_replay", None)
        if enable_trace and not self.model[0].long_context and os.getenv("INKLING_TRACE_CHUNK_PREFILL") == "1":
            if replay is None:
                from .traced_prefill import TracedPrefill
                replay = TracedPrefill(self.model[0], self._streams is not None)
            replay.compile(self.model_args[0].prefill_buckets)
            self._chunk_prefill_replay = replay
        if self._streams is not None:
            result = self._streams.warm(enable_trace)
        else:
            if _DEVICE_GREEDY:
                kwargs = dict(kwargs, greedy_only=True)          # the device samples greedy rows only
            result = super().warmup_model_decode(*args, enable_trace=enable_trace, **kwargs)
        if enable_trace and replay is not None:
            replay.capture()
        private = getattr(self, "_private_prefill", None)
        if private is not None and private.deferred:
            private.warm_with_spec(self._spec.engine)
        if (self._streams is not None and self.model[0].long_context
                and self._spec is not None and os.getenv("INKLING_MTP_VERIFY_WARM") == "1"
                and os.getenv("INKLING_MTP_REUSE") == "1"):
            # Server startup only. No request owns these slots yet, and
            # prepare() rolls each recurrent state back after warm-up.
            lane = getattr(self, "_prompt_lane", None)
            engine = self._spec.engine
            # The runner can call this hook twice. Once the verification
            # traces exist, prepare() below changes nothing. Let the lane
            # validate its signature rather than unconditionally rebuilding.
            if lane is not None and not engine.traces:
                lane.release()
            engine.prepare([0] * engine.batch)
            # The verification traces keep result buffers. Record the
            # prompt lane after they exist so that its scratch excludes them.
            if lane is not None:
                lane.prepare()
            meminfo.report(self.mesh_device, "after packed verification warmup")
            self._pool_prefix_ready = True
        return result

    @classmethod
    def spec_plan(cls, vllm_config, max_num_seqs, requested_k):
        from .draft_serving import plan
        return plan(vllm_config, max_num_seqs, requested_k)

    def propose_draft_tokens(self, num_drafts, committed_tokens, committed_positions, accepted_counts, hidden=None):
        return self._spec.propose(num_drafts, committed_tokens, committed_positions, accepted_counts, hidden)

    def decode_forward(self, *args, page_tables_per_layer=None, **kwargs):
        stacks = getattr(self, "_stacks", None)
        if stacks is not None:
            stacks.note_decode_thread()
        clock = getattr(self, "_clock", None)
        if clock is None:
            return self._decode_call(*args, page_tables_per_layer=page_tables_per_layer, **kwargs)
        clock.enter()
        try:
            return self._decode_call(*args, page_tables_per_layer=page_tables_per_layer, **kwargs)
        finally:
            clock.exit()

    def _decode_forward_trace_text(self, *args, **kwargs):
        self._capture_variants_together(*args, **kwargs)
        clock = getattr(self, "_clock", None)
        if clock is not None:
            clock.mark("launch0")
        out = super()._decode_forward_trace_text(*args, **kwargs)
        if clock is not None:
            clock.mark("launch1")
        return out

    def _capture_variants_together(self, tokens, current_pos, page_table=None, kv_cache=None, on_device_sampling=False,
                                   **_):
        """A decode trace variant (False: the logits, True: the greedy token) that is missing while the other one is
        live would be captured lazily, its persistent inputs allocated behind the live trace, whose replays write
        there (round 13: the trace allocation tracker stopped the device-greedy server at the first greedy request
        after a sampled one). Instead: release the live variants, stage the inputs of every variant before any is
        recorded, and record them all now, as the base Generator's warm-up does (precapture_decode_trace_variants),
        without its compile pass, which would run the step once more. Happens once after a prefill released the
        traces, when the other kind of request comes."""
        ids = getattr(self, "trace_ids_decode", None)
        if not ids or ids.get(on_device_sampling):
            return
        live = [key for key in (False, True) if key != on_device_sampling and ids.get(key)]
        if not live or not hasattr(self, "_prepare_decode_trace_text") or not hasattr(self, "_record_decode_trace_text"):
            return
        self._release_decode_traces(live)
        staged = getattr(self, "_prepared_decode_traces", None)
        if staged is None:
            staged = self._prepared_decode_traces = {}
        keys = [on_device_sampling, *live]
        for key in keys:
            if key not in staged:
                staged[key] = self._prepare_decode_trace_text(tokens, current_pos, page_table=page_table,
                                                              kv_cache=kv_cache, on_device_sampling=key,
                                                              skip_precompile=True)
        for key in keys:
            trace_ids, outputs, *inputs = self._record_decode_trace_text(staged.pop(key))
            self.trace_ids_decode[key] = trace_ids
            self.trace_inputs_decode[key] = inputs
            self.trace_output_decode[key] = outputs
        self._recapture_long_decode = set(getattr(self, "_recapture_long_decode", None) or ()) - set(keys)
        print(f"[inkling] decode trace variants {keys} captured together (inputs staged before recording)", flush=True)

    def read_decode_output(self, tt_out, *args, **kwargs):
        clock = getattr(self, "_clock", None)
        if clock is None:
            return super().read_decode_output(tt_out, *args, **kwargs)
        clock.mark("read0")
        if not (kwargs.get("async_read") or (args and args[0])):
            ttnn.synchronize_device(self.mesh_device)          # INKLING_HOST_TIMING: the device's end of the step
            clock.mark("sync")
        out = super().read_decode_output(tt_out, *args, **kwargs)
        clock.mark("read1")
        return out

    def _decode_call(self, *args, page_tables_per_layer=None, **kwargs):
        if "reset_batch" in kwargs:
            # decode_input_update_contract 1: the four reload commands replace the legacy keyword (the plugin's
            # the version-1 adapter must reject it).
            raise TypeError("reset_batch is the legacy reload keyword; this adapter takes the four reload commands")
        if kwargs.get("spec_mode") is not None:
            tokens = args[0] if args else kwargs["tokens"]
            positions = args[1] if len(args) > 1 else kwargs["start_pos"]
            pages = kwargs["page_table"]
            pages = pages[0] if isinstance(pages, list) else pages
            if self._streams is not None:
                return self._spec.verify(tokens, positions, pages, kwargs["num_valid_drafts"],
                                         kwargs["accepted_counts"], kwargs["spec_mode"], kwargs.get("slot_remap"))
            return self._spec.verify(tokens, positions, pages, kwargs["num_valid_drafts"],
                                     kwargs["accepted_counts"], kwargs["spec_mode"])
        sampled = kwargs.get("sampling_params") is not None
        if sampled:
            # INKLING_DEVICE_GREEDY: the base Generator's device-sampled variant with its sampling left to the model
            # (defer_device_sampling): the decode trace itself ends with the argmax (InklingModel._head_greedy).
            if not _DEVICE_GREEDY or self._streams is not None:
                raise ValueError("Sampling on the device needs INKLING_DEVICE_GREEDY=1 and one request")
            greedy_rows(kwargs["sampling_params"])
            read = kwargs.get("read_from_device", True)
            kwargs = dict(kwargs, sampling_params=None, defer_device_sampling=True, read_from_device=False)
        if self._streams is not None:
            tokens = args[0] if args else kwargs["tokens"]
            pos = args[1] if len(args) > 1 else kwargs["start_pos"]
            pages = kwargs["page_table"]
            if isinstance(pages, list):
                pages = pages[0]
            result = self._streams.decode(tokens, pos, pages, kwargs.get("slot_remap"), kwargs.get("enable_trace", False))
            if _SCHEDULER_ROWS and trace_handoff.MARKERS:
                print(f"[inkling:scheduled] decode_complete first_blocks={pages[:,0].tolist()} "
                      f"pos={pos.reshape(-1).tolist()}", flush=True)
            return self._vllm_width(result)
        if trace_handoff.MODE == "reserve" and kwargs.get("enable_trace"):
            if getattr(self, "trace_ids_decode", {}).get(False):
                raise RuntimeError("Reserve-only control unexpectedly captured a decode trace")
            kwargs = dict(kwargs, enable_trace=False)
        if trace_handoff.MODE == "capture" and kwargs.get("enable_trace"):
            # Warmup pre-captures all variants before its first decode call on the pinned generator.
            # Keep the trace and all its buffers live, including during warmup, but dispatch eagerly.
            if not self.model[0].long_context or not getattr(self, "trace_ids_decode", {}).get(False):
                raise RuntimeError("Capture control requires a pre-captured long-context host-sampled trace")
            kwargs = dict(kwargs, enable_trace=False)
        cache = self._prefix
        if cache is not None:                                    # which sequence the device state belongs to, and the
            if "enable_trace" in kwargs:                         # state at a block boundary before this step passes it
                self._last_decode_trace = bool(kwargs["enable_trace"])
            try:
                tokens = torch.as_tensor(args[0] if args else kwargs["tokens"]).reshape(-1)
                start = torch.as_tensor(args[1] if len(args) > 1 else kwargs["start_pos"]).reshape(-1)
                if tokens.numel() == 1:
                    cache.before_decode_step(_RowEngine(self), int(tokens[0]), int(start[0]))
                else:
                    cache.tracker.reset()
            except Exception as e:  # noqa: BLE001  (bookkeeping must never fail a step)
                cache.disable(f"bookkeeping before a decode step failed ({type(e).__name__}: {str(e)[:120]})")
        pending = getattr(self, "_recapture_long_decode", None) or set()
        recapture = sampled in pending and kwargs.get("enable_trace")
        if recapture:
            # Warmup already compiled this fixed decode shape. An eager compile pass
            # here would consume the first token twice and shift all convolution histories.
            kwargs = dict(kwargs, skip_trace_precompile=True)
        try:
            out = super(HybridAttentionForCausalLM, self).decode_forward(*args, **kwargs)
            if recapture:
                self._recapture_long_decode = pending - {sampled}
        except BaseException:
            if cache is not None:
                cache.tracker.reset()                            # a failed step leaves a state no digest describes
            raise
        if sampled:
            # The device output of the greedy token; read here only when the caller asked for host tensors.
            return self.process_decode_output_host(self.read_decode_output(out), is_tokens=True) if read else out
        if trace_handoff.STATE and getattr(self, "_handoff_decode_position", None) is not None:
            pos = args[1] if len(args) > 1 else kwargs["start_pos"]
            position = int(torch.as_tensor(pos).reshape(-1)[0])
            if position == self._handoff_decode_position:
                logits = out[0] if isinstance(out, tuple) else out
                trace_handoff.state(self.model[0], "decode", position, logits)
                self._handoff_decode_position = None
        ids = getattr(self, "trace_ids_decode", None)           # the base Generator's captured decode traces
        if ids and any(bool(v) for v in (ids.values() if hasattr(ids, "values") else ids)):
            meminfo.report(self.mesh_device, "after the decode trace capture")      # printed once
        return self._vllm_width(out)

    def process_decode_output_host(self, tt_out, is_tokens=False, *args, **kwargs):
        """The plugin's own read-back of a decode step (decode_forward(read_from_device=False) returns the traced
        device output; the one-slot server reads it here): the logits as wide as vLLM expects too, see _vllm_width.
        Token outputs pass unchanged."""
        clock = getattr(self, "_clock", None)
        if clock is None:
            out = super().process_decode_output_host(tt_out, is_tokens, *args, **kwargs)
            return out if is_tokens else self._vllm_width(out)
        clock.mark("proc0")
        if not getattr(self, "_clock_spec_said", False):          # INKLING_HOST_TIMING: what the host converts
            self._clock_spec_said = True
            first = tt_out[0] if isinstance(tt_out, (list, tuple)) and tt_out else tt_out
            first = first[0] if isinstance(first, tuple) else first
            try:
                print(f"[inkling:host] decode output on the host: shape {tuple(first.shape)}, padded "
                      f"{tuple(first.padded_shape)}, {first.layout}, {first.dtype}", flush=True)
            except Exception as e:  # noqa: BLE001  (a report only)
                print(f"[inkling:host] decode output on the host: {type(first).__name__} ({e})", flush=True)
        out = super().process_decode_output_host(tt_out, is_tokens, *args, **kwargs)
        clock.mark("proc_mid")
        out = out if is_tokens else self._vllm_width(out)
        clock.mark("proc1")
        return out

    def switch_mode(self, mode):
        self.mode = str(mode)

    # ---- vLLM model-interface (registry classification) --------------------------------------------
    # vLLM's ModelConfig inspects the architecture class *before* the TT plugin prefixes it and only accepts
    # models that structurally satisfy `VllmModelForTextGeneration` (`__init__(vllm_config=...)`, `embed_input_ids`,
    # `forward(input_ids, positions)`, `compute_logits`). Shipped TT models pass because their bare HF name
    # resolves to upstream's class; a bundle-only architecture has to carry the interface itself. The TT runner
    # never calls these (it drives prefill_forward/decode_forward); they are thin working wrappers around the same
    # device path, host-sampling, one sequence.
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embedding stage (embedding + embed norm) as a torch [B, S, D] f32 tensor."""
        shape = tuple(input_ids.shape)
        h = self.model[0]._embed(self._dev_tokens(input_ids))                            # [1, B*S, D]
        return ttnn.to_torch(h).reshape(*shape, -1).to(torch.float32)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, **kwargs) -> torch.Tensor:
        """Logits for one decode step ([B, 1] tokens) or one prefill ([1, S] tokens)."""
        if input_ids.shape[-1] == 1:
            kwargs.setdefault("reload_inputs", True)                                        # base Generator contract
            kwargs.setdefault("reload_page_table", False)
            return self.decode_forward(input_ids, positions, **kwargs)[0]                  # [B, 1, V] logits
        assert input_ids.shape[0] == 1, "Inkling adapter: prefill supports one sequence per batch"
        return self.prefill_forward(input_ids, prompt_lens=torch.tensor([input_ids.shape[1]]), **kwargs)  # [1, 1, V]

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The TT model already applies lm_head + softcap on device; the returned tensor is the logits."""
        return hidden_states


if _IMAGES:
    from vllm.multimodal import MULTIMODAL_REGISTRY
    from .vision import vllm_processor as _vllm_images
    InklingForCausalLM = MULTIMODAL_REGISTRY.register_processor(
        _vllm_images.InklingMultiModalProcessor, info=_vllm_images.InklingProcessingInfo,
        dummy_inputs=_vllm_images.InklingDummyInputsBuilder)(InklingForCausalLM)
