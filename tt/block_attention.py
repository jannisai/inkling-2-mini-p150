# SPDX-License-Identifier: MIT
"""BlockAttentionResidual (BAR): 1-query (or nq-query) attention over the block-states stack:
    stacked = rmsnorm(cat([block_states, partial])) ; out = softmax(q . stacked^T / sqrt(D)) . stacked
K = n+1 <= 5, so explicit reductions over a batched 3-D [S,K,D] layout (validated in tt_port).
Op-count notes (decode is trace-replayed: every op costs ~5 us on the device): the query is stored pre-permuted
([1,D,nq]) and K == 1 (the first BAR of layer 0) is the normalized partial itself. The softmax stays exact:
ttnn's fused kernel is 4x cheaper but puts ~2e-3 relative error on the BAR output (measured), too much for the
mixing path every block reads from."""
import os

import ttnn
from . import prefill_depth
from .attention.operations import softmax_lastdim, matmul_ck, rms_norm_fused

# Block-state stack layout for prefill. kd = [K,1,S,D] with batched BAR ops (default; ~8% faster prefill, gate-
# validated against HF). legacy = [1,1,S,K*D] with per-slice BAR ops (INKLING_BS_LAYOUT=legacy). The kd layout first
# shipped with the previous-pass slice inverted (entries [0, n_pre+1) instead of [n_pre+1, K)), which built every
# loop message from the wrong block states and put the prefill 10x further from HF; fixed, see model._body.
_BS_KD = __import__('os').environ.get("INKLING_BS_LAYOUT", "kd") == "kd"


class Messages(list):
    """The four message rows of a loop visit (q, k, v, mlp). `normalized`: their unit-RMS forms with `eps` when one
    program made them for the whole pass (INKLING_ROW_TAIL_UNIT), else None."""
    def __init__(self, rows, normalized=None, eps=None):
        super().__init__(rows)
        self.normalized, self.eps = normalized, eps


class DecodeRows:
    """Normalized rows owned by one decode step. Each loop pass keeps its own immutable prefix."""
    def __init__(self, entries=()):
        self.entries = entries
        self.count = len(entries)
        self._last_partial = None
        self._tail_projection = None        # (QKV panel, row index, partial, norm)
        self._current = None
        self._stacked = None
        self._mixed = None                  # (partial, query, row): the mix of that partial under that query
        self._normed = None                 # (partial, norm, row): that mix through a weighted norm, bfloat16
        self._unit = None                   # (mix row, eps, row): that mix with unit RMS

    def remember(self, partial, normalized, *, mixed=None, normed=None, unit=None):
        """A program that produced `partial` also normalized it. mixed = (query, row): it also mixed it with the
        entries under that query (a BlockAttentionResidual's q_col). normed = (norm, row): and passed the mix
        through that RMSNorm, as bfloat16. unit = (eps, row): the mix with unit RMS. All are handed out for this
        partial, mix and these objects only."""
        self._last_partial=partial
        self._current=normalized
        self._stacked=None
        self._mixed = None if mixed is None else (partial, *mixed)
        self._tail_projection = None
        self._normed = None if normed is None else (partial, *normed)
        self._unit = None if unit is None or mixed is None else (mixed[1], *unit)

    def normalized(self, partial):
        if os.getenv("INKLING_DECODE_REUSE_BANK") != "1":
            return rms_norm_fused(partial, 1e-6)
        if self._last_partial is not partial:
            self._last_partial = partial
            self._current = rms_norm_fused(partial, 1e-6)
            self._stacked = None
        return self._current

    def unit_of(self, mix, eps):
        """The unit-RMS row remember() was given for this mix row and this eps, or None."""
        if (os.getenv("INKLING_DECODE_REUSE_BANK") == "1" and self._unit is not None
                and self._unit[0] is mix and self._unit[1] == eps):
            return self._unit[2]
        return None

    def normed(self, partial, norm):
        """The row remember() was given for this partial and this norm, or None."""
        if (os.getenv("INKLING_DECODE_REUSE_BANK") == "1" and self._normed is not None
                and self._normed[0] is partial and self._normed[1] is norm):
            return self._normed[2]
        panel = getattr(self, "_tail_projection", None)
        if (panel is not None and os.getenv("INKLING_DECODE_REUSE_BANK") == "1"
                and panel[2] is partial and panel[3] is norm):
            i = panel[1]
            return panel[0][:, :, i:i+1, :]
        return None

    def packed(self, current):
        from .kernels.decode_row_pack import pack
        if os.getenv("INKLING_DECODE_REUSE_BANK") != "1":
            return pack((*self.entries, current))
        if self._stacked is None:
            self._stacked = pack((*self.entries, current))
        return self._stacked

    def append(self, row):
        norm = self.normalized(row)
        result = DecodeRows((*self.entries, norm))
        result._tail_entries = getattr(self, "_tail_entries", 0)
        if norm is not None and norm is getattr(self, "_tail_normalized", None):
            result._tail_entries |= 1 << self.count
        return result

    def previous_pass(self, pre_count):
        result = DecodeRows(self.entries[pre_count + 1:])
        result._tail_entries = getattr(self, "_tail_entries", 0) >> (pre_count + 1)
        return result

    def mix(self, partial, query, scale, compute_config):
        if (os.getenv("INKLING_DECODE_REUSE_BANK") == "1" and self._mixed is not None
                and self._mixed[0] is partial and self._mixed[1] is query):
            return [self._mixed[2]]
        current = self.normalized(partial)
        if not self.entries:
            return [current] * query.shape[-1]
        shards = int(os.getenv("INKLING_DECODE_FPU_MIX", "0"))
        if shards > 0 and query.shape[-1] <= 16 and partial.shape[-1] % (32 * shards) == 0:
            from .kernels.bank_fused import mix
            return mix((*self.entries, current), query, scale, compute_config, shards=shards)
        stacked = self.packed(current)
        logits = ttnn.matmul(stacked, query, compute_kernel_config=compute_config)
        if query.shape[-1] <= 16 and os.getenv("INKLING_DECODE_SOFTMIX") == "1":
            from .kernels.decode_softmix import mix
            return mix(logits, stacked, scale, compute_config)
        scores = ttnn.mul(ttnn.permute(logits, (0, 2, 1)), scale)
        probabilities = softmax_lastdim(scores)
        mixed = ttnn.matmul(probabilities, stacked, compute_kernel_config=compute_config)
        width = partial.shape[-1]
        rows = ttnn.reshape(mixed, (1, 1, query.shape[-1], width))
        if query.shape[-1] == 1:
            return [rows]
        if query.shape[-1] > 16:
            from .kernels.decode_unbind import unbind
            return unbind(rows)
        return [rows[:, :, i:i+1, :] for i in range(query.shape[-1])]


def normalized_partials(banks, partials, width):
    """Normalize only missing entries. Rows stay private to their own residual banks."""
    from .attention.operations import _rownorm_fits, _rownorm_unweighted
    from .kernels.rownorm import normalize_many
    reuse = os.getenv("INKLING_DECODE_REUSE_BANK") == "1"
    current = [None] * len(banks)
    pending = []
    for i, (bank, partial) in enumerate(zip(banks, partials)):
        if reuse and bank._last_partial is partial:
            current[i] = bank._current
        else:
            pending.append(i)
    fresh = [partials[i] for i in pending]
    if (len(fresh) > 1 and all(_rownorm_fits(x, width) and x.memory_config() == fresh[0].memory_config()
                               for x in fresh)):
        op = _rownorm_unweighted(fresh[0], 1e-6)
        for i, value in zip(pending, normalize_many(fresh, [op] * len(fresh), ttnn.float32)):
            current[i] = value
            if reuse:
                banks[i]._last_partial, banks[i]._current, banks[i]._stacked = partials[i], value, None
    else:
        for i in pending:
            current[i] = banks[i].normalized(partials[i])
    return current


def mix_request_banks(mixers, banks, partials):
    """Use one reduction worker group per live request. Each group owns all its output rows."""
    if os.getenv("INKLING_STREAM_BANK_MIX") != "1":
        return None
    mixer = mixers[0]
    shards = int(os.getenv("INKLING_DECODE_FPU_MIX", "0"))
    if (mixer is None or shards < 1 or any(item is not mixer for item in mixers)
            or mixer.num_queries > 16 or mixer.D % (32 * shards)
            or not all(isinstance(bank, DecodeRows) and bank.count == banks[0].count for bank in banks)):
        return None
    grid = mixer.mesh_device.compute_with_storage_grid_size()
    if len(banks) * shards > grid.x * grid.y:
        return None

    reuse = os.getenv("INKLING_DECODE_REUSE_BANK") == "1"
    if reuse and all(bank._mixed is not None and bank._mixed[0] is partial and bank._mixed[1] is mixer.q_col
                     for bank, partial in zip(banks, partials)):
        return [[bank._mixed[2]] for bank in banks]            # the previous visit's row chains mixed them
    current = normalized_partials(banks, partials, mixer.D)
    if not banks[0].entries:
        return [[row] * mixer.num_queries for row in current]
    from .kernels.bank_fused import mix_many
    entries = [(*bank.entries, row) for bank, row in zip(banks, current)]
    return mix_many(entries, mixer.q_col, mixer.scale, mixer.ck, shards=shards)


class BundleRequest:
    """A loop pass's message bundle that the visit generator asks its driver for (INKLING_GROUP_MESSAGE_BUNDLE,
    decode60 round 22, original): one request's rows of bundle.rows(bank, partial). A driver of one request computes
    it as before (rows()); the grouped step computes the bundles of all its rows together (bundle_rows_many)."""
    def __init__(self, bundle, bank, partial):
        self.bundle, self.bank, self.partial = bundle, bank, partial

    def rows(self):
        return self.bundle.rows(self.bank, self.partial)


def bundle_rows_many(requests):
    """The message bundles of several rows (requests, or the rows of one sequence: each has its own block states) as
    the fused mix of all of them (kernels/bank_fused.mix_many, INKLING_DECODE_FPU_MIX workers a row), one program
    per 16 queries, in place of about ten programs a row; the current rows normalized as mix_request_banks does.
    Falls back to each request's own rows() where the fused mix does not take them (decided before any program)."""
    fallback = lambda: [request.rows() for request in requests]  # noqa: E731
    first = requests[0].bundle
    shards = int(os.getenv("INKLING_DECODE_FPU_MIX", "0"))
    banks = [request.bank for request in requests]
    parts = getattr(first, "query_parts", None)
    if (len(requests) < 2 or parts is None or shards < 1 or first.D % (32 * shards)
            or any(request.bundle is not first for request in requests)
            or not all(isinstance(bank, DecodeRows) and bank.count == banks[0].count for bank in banks)
            or not banks[0].entries or banks[0].count + 1 > 32):
        return fallback()
    grid = first.mesh_device.compute_with_storage_grid_size()
    if len(requests) * shards > grid.x * grid.y:
        return fallback()
    from .attention.operations import _rownorm_fits, _rownorm_unweighted
    from .kernels.bank_fused import mix_many
    from .kernels.rownorm import normalize_many

    partials = [request.partial for request in requests]
    if all(_rownorm_fits(x, first.D) and x.memory_config() == partials[0].memory_config() for x in partials):
        current = normalize_many(partials, [_rownorm_unweighted(partials[0], 1e-6)] * len(partials), ttnn.float32)
    else:
        current = [bank.normalized(x) for bank, x in zip(banks, partials)]
    entries = [(*bank.entries, row) for bank, row in zip(banks, current)]
    rows = [[] for _ in requests]
    for part in parts:
        for out, mixed in zip(rows, mix_many(entries, part, first.scale, first.ck, shards=shards)):
            out.extend(mixed)
    return rows


class BlockAttentionResidual:
    def __init__(self, mesh_device, query, num_queries=1):
        self.mesh_device = mesh_device
        self.D = query.shape[-1]
        self.num_queries = num_queries if query.dim() == 2 else 1
        q = query.float().reshape(self.num_queries, self.D)                         # [nq, D]
        self.q2 = ttnn.as_tensor(q.T.contiguous(), device=mesh_device, dtype=ttnn.float32,                 # [D, nq]
                                 layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.q_col = ttnn.reshape(self.q2, (1, self.D, self.num_queries))           # [1, D, nq] (decode path)
        self.scale = 1.0 / (self.D ** 0.5)
        self.eps = 1e-6
        self.ck = matmul_ck()
        self.tail_query = None                        # the scaled query cut into worker spans (attach_tail)
        self._host_query = q if self.num_queries == 1 else None
        if self.num_queries <= 16 and os.getenv("INKLING_DEPTH_TABLE") in ("prepare", "long", "1"):
            self._prefill_queries = q
        # The query in parts of 16 for the fused mix of several requests' bundles (bundle_rows_many, switched per
        # call): built at construction, as device tensors must exist before a decode trace is captured.
        self.query_parts = None
        if self.num_queries > 16 and self.num_queries % 16 == 0 and self.D % 32 == 0:
            self.query_parts = [
                ttnn.reshape(ttnn.as_tensor(q[i:i + 16].T.contiguous(), device=mesh_device, dtype=ttnn.float32,
                                            layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG),
                             (1, self.D, 16))
                for i in range(0, self.num_queries, 16)]

    def attach_tail(self):
        """Give a one-query mix its query, scaled by 1/sqrt(D), in the layout of the fused row chain
        (kernels/row_tail.py). Built at construction: device tensors must exist before a decode trace is captured."""
        from .kernels.row_tail import Spans
        if self._host_query is not None:
            self.tail_query = Spans(self.mesh_device, (self._host_query * self.scale).numpy())

    def rows(self, block_states, partial, *, norm_next=False):
        """Return one [1,1,S,D] tensor per query."""
        if isinstance(block_states, DecodeRows):
            return block_states.mix(partial, self.q_col, self.scale, self.ck)
        if isinstance(block_states, prefill_depth.PrefillBlockBank):
            return block_states.mix(partial, self.q2, self.num_queries, self.scale, self.ck,
                                    getattr(self,"score_panel",None), norm_next=norm_next)
        S = partial.shape[-2]
        packed = ttnn.reshape(self(block_states, partial), (S, self.num_queries * self.D))
        return [ttnn.reshape(packed[:, i * self.D:(i + 1) * self.D], (1, 1, S, self.D))
                for i in range(self.num_queries)]

    def __call__(self, block_states, partial):
        """block_states: [1,1,S,n*D] f32 (or None for n=0), partial: [1,1,S,D] f32. Returns [1,1,S*nq,D] f32
        (row-major [S, nq, D]).
        Layout note: TILE tensors are padded to 32 on their second-to-last dim, so a 3-D [S,K,D] stack with
        K <= 7 physically costs S*32*D*4 bytes (600 MB at S=2048). Prefill therefore keeps the stack as 2-D
        column slices [S,D] and the output as [S,nq,D/32,32]; only decode (S=1) uses the small 3-D forms."""
        if isinstance(block_states, (DecodeRows, prefill_depth.PrefillBlockBank)):
            rows = self.rows(block_states, partial)
            if len(rows) == 1:
                return rows[0]
            return ttnn.reshape(ttnn.concat(rows, dim=-1), (1, 1, partial.shape[-2] * len(rows), self.D))
        S = partial.shape[-2]
        D, nq = self.D, self.num_queries
        f32 = ttnn.float32
        pf = partial if partial.dtype == f32 else ttnn.typecast(partial, f32)
        if block_states is not None and _BS_KD and S > 1:                     # prefill layout [K,1,S,D]: batched over K
            bs = block_states if block_states.dtype == f32 else ttnn.typecast(block_states, f32)
            st = ttnn.concat([bs, pf], dim=0)                                       # [K,1,S,D] (plain 4-D concat, no views)
            K = st.shape[0]
            if K == 1:
                return ttnn.reshape(rms_norm_fused(ttnn.reshape(st, (S, D)), self.eps), (1, 1, S, D))
            st_n = rms_norm_fused(ttnn.reshape(st, (K * S, D)), self.eps)           # [K*S,D] rows (2-D: fused kernel + matmul
            scores = ttnn.reshape(ttnn.mul(ttnn.matmul(st_n, self.q2, compute_kernel_config=self.ck), self.scale), (K, S, nq))   # [K,S,nq]
            mx = ttnn.max(scores, dim=0, keepdim=True)                               # softmax over the stack (dim 0):
            e = ttnn.exp(ttnn.sub(scores, mx))                                        # no permute of TILE-padded scores
            probs = ttnn.div(e, ttnn.sum(e, dim=0, keepdim=True))                     # [K,S,nq]
            # weighted sum per k on [S,nq,D/32,32] views: a [.,1,D] TILE tensor would be padded to 32 rows (32x memory)
            st_n4 = ttnn.reshape(st_n, (K, S, 1, D // 32, 32))
            p4 = ttnn.reshape(probs, (K, S, nq, 1, 1))
            out = None
            for k in range(K):
                term = ttnn.mul(st_n4[k], p4[k])                                      # [S,nq,D/32,32]
                out = term if out is None else ttnn.add(out, term)
            return ttnn.reshape(out, (1, 1, S * nq, D))
        if block_states is None:
            stacked = pf
        else:
            stacked = ttnn.concat([block_states if block_states.dtype == f32 else ttnn.typecast(block_states, f32), pf], dim=-1)
        K = stacked.shape[-1] // D
        if S == 1:
            st = ttnn.reshape(stacked, (S, K, D))
            sq = ttnn.mul(st, st)
            inv = ttnn.rsqrt(ttnn.add(ttnn.mean(sq, dim=-1), self.eps), fast_and_approximate_mode=False)
            st_n = ttnn.mul(st, ttnn.unsqueeze(inv, dim=-1))                 # [S,K,D] normalized (exact; 3-D input:
            del sq                                                         # the fused kernel mis-handles [1,K,D])
            if K == 1:                                                       # softmax over one entry is identically 1
                return ttnn.reshape(st_n, (1, 1, S * nq, D))
            scores = ttnn.mul(ttnn.permute(ttnn.matmul(st_n, self.q_col, compute_kernel_config=self.ck), (0, 2, 1)), self.scale)
            probs = softmax_lastdim(scores)                                  # [S,nq,K] exact
            return ttnn.reshape(ttnn.matmul(probs, st_n, compute_kernel_config=self.ck), (1, 1, S * nq, D))
        stacked2 = ttnn.reshape(stacked, (S, K * D))                          # [S, K*D] (legacy [1,1,S,K*D] input)
        scs, st_ns = [], []
        for k in range(K):
            st_k = ttnn.slice(stacked2, [0, k * D], [S, (k + 1) * D])       # [S,D]
            st_n_k = rms_norm_fused(st_k, self.eps)                         # [S,D] (1 op)
            if K == 1:                                                      # nq == 1 here: out = normalized partial
                return ttnn.reshape(st_n_k, (1, 1, S, D))
            scs.append(ttnn.unsqueeze(ttnn.matmul(st_n_k, self.q2, compute_kernel_config=self.ck), dim=2))   # [S,nq,1]
            st_ns.append(ttnn.reshape(st_n_k, (S, 1, D // 32, 32)))
        scores = ttnn.mul(ttnn.concat(scs, dim=2), self.scale)               # [S,nq,K]
        probs = softmax_lastdim(scores)
        out = None
        for k in range(K):
            p_k = ttnn.reshape(probs[:, :, k:k + 1], (S, nq, 1, 1))          # [S,nq,1,1]
            term = ttnn.mul(st_ns[k], p_k)                                   # [S,nq,D/32,32]
            out = term if out is None else ttnn.add(out, term)
        return ttnn.reshape(out, (1, 1, S * nq, D))
