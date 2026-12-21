"""Block-state mixing for a chunk. Stored entries are immutable normalized FP32 rows."""
import os
from dataclasses import dataclass, field

import ttnn

from .attention.operations import rms_norm_fused


class VisitMessages(list):
    """Four private prefill rows. Only the MLP message survives Q/K/V input projection."""

    def consumed_inputs(self):
        self[:3] = [None, None, None]


def stock_mix_enabled():
    return os.getenv("INKLING_CACHED_BLOCK_MIX") == "1"


def normalized(x):
    rows, width = (x.shape[-2], x.shape[-1])
    if x.dtype != ttnn.float32:
        x = ttnn.typecast(x, ttnn.float32)
    y = rms_norm_fused(ttnn.reshape(x, (rows, width)), 1e-6)
    return ttnn.reshape(y, (1, 1, rows, width))


def build_panels(blocks, device):
    """Place each query wholly in one 16-column face of its score tile."""
    import torch
    group = []
    next_col = 0
    def flush():
        if not group:
            return
        packed = torch.zeros(group[0][0].D,32)
        for block,at in group:
            packed[:,at:at+block.num_queries] = block._prefill_queries.T
        panel = ttnn.as_tensor(packed, device=device, dtype=ttnn.float32,
                                layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for block,at in group:
            block.score_panel = (panel,at)
            del block._prefill_queries
    for block in blocks:
        if block is None:
            continue
        n = block.num_queries
        if not 1 <= n <= 16:
            raise ValueError("A depth mixing panel accepts up to sixteen queries per visit")
        if next_col%16 + n > 16:
            next_col += 16-next_col%16
        if next_col + n > 32:
            flush()
            group = []
            next_col = 0
        group.append((block,next_col))
        next_col += n
    flush()


@dataclass(frozen=True)
class PrefillBlockBank:
    entries: tuple = ()
    # A bank belongs to one prefill. Some layers score their residual and
    # immediately append the same immutable tensor to this bank.
    norm_cache: list = field(default_factory=list, compare=False, repr=False)

    # A new prefill owns all dictionaries. Appends share scores for the
    # unchanged prefix. Restarting the loop slices scores with their states.
    panels: tuple = field(default_factory=tuple, compare=False, repr=False)

    def normalized_partial(self, partial):
        if os.getenv("INKLING_REUSE_BLOCK_NORM") != "1":
            return normalized(partial)
        if self.norm_cache and self.norm_cache[0] is partial:
            return self.norm_cache[1]
        value = normalized(partial)
        self.norm_cache[:] = [partial, value]
        return value

    @property
    def count(self):
        return len(self.entries)

    def append(self, partial):
        return PrefillBlockBank((*self.entries, self.normalized_partial(partial)), panels=(*self.panels, {}))

    def previous_pass(self, pre_count):
        return PrefillBlockBank(self.entries[pre_count + 1:], panels=self.panels[pre_count + 1:])

    def folded_states(self, rows, nq):
        # Preserve the original FP32 states for scores and multi-query visits.
        # An immutable state owns exactly one rounded payload per prompt.
        mode = os.getenv("INKLING_FOLDED_HISTORY", "0")
        if mode == "0" or nq != 1 or rows not in (4096, 4224, 8192) or os.getenv("INKLING_DEPTH_FOLD") != "1":
            return self.entries
        if mode not in ("bf16", "expand"):
            raise ValueError("Expected INKLING_FOLDED_HISTORY=0, bf16 or expand")
        key = ("mix_history", mode)
        result = []
        for state, cache in zip(self.entries, self.panels, strict=True):
            if key not in cache:
                narrow = ttnn.typecast(state, ttnn.bfloat16)
                cache[key] = narrow if mode == "bf16" else ttnn.typecast(narrow, ttnn.float32)
            result.append(cache[key])
        return tuple(result)

    def mix(self, partial, query, nq, scale, compute_config, panel=None, *, norm_next=False):
        if not self.entries:
            return [self.normalized_partial(partial)] * nq
        depth = len(self.entries) + 1
        rows, width = (partial.shape[-2], partial.shape[-1])
        if os.getenv("INKLING_DEPTH_GAINS") == "1" and depth<=32 and nq<=16:
            from .kernels.depth_gains import probabilities
            from .kernels.prefill_mix import weighted_rows
            mode = os.getenv("INKLING_DEPTH_TABLE")
            if (panel is not None and (mode == "1" or (mode == "long" and rows >= 2048))
                    and len(self.panels) == len(self.entries)):
                qs, offset = panel
                key = (qs.buffer_address(), scale, compute_config.math_fidelity)
                past = []
                for state,cache in zip(self.entries,self.panels,strict=True):
                    if key not in cache:
                        cache[key] = probabilities([state],qs,1,scale,compute_config,raw=True)
                    past.append(cache[key])
                use_unit = os.getenv("INKLING_DEPTH_UNIT", "0")
                if ((use_unit == "1" or (use_unit == "long" and rows >= 2048))
                        and depth <= 12 and width == 2304 and partial.dtype == ttnn.float32
                        and tuple(partial.shape) == (1,1,rows,width) and partial.layout == ttnn.TILE_LAYOUT
                        and partial.memory_config() == ttnn.DRAM_MEMORY_CONFIG
                        and os.getenv("INKLING_WIDE_RMS") == "1" and os.getenv("INKLING_FUSED_NORMS") != "1"
                        and not (self.norm_cache and self.norm_cache[0] is partial)):
                    # Most one-query visits never need the normalized residual again.
                    # A later append can normalize an uncached residual on demand.
                    joined = os.getenv("INKLING_DEPTH_MIX", "0")
                    if (joined in ("1", "long", "wider") and depth <= 5 and
                            ((nq == 1 and (joined == "1" or rows >= 2048)) or (joined == "wider" and nq == 3 and
                              ((rows >= 4096 and depth == 2) or (rows >= 8192 and depth < 5))))):
                        return probabilities([partial],qs,nq,scale,compute_config,past=past,unit=True,
                                             mix=(self.folded_states(rows,nq),offset), norm_next=norm_next)
                    probs,current = probabilities([partial],qs,nq,scale,compute_config,past=past,unit=True)
                    if os.getenv("INKLING_REUSE_BLOCK_NORM") == "1":
                        self.norm_cache[:] = [partial,current]
                else:
                    current = self.normalized_partial(partial)
                    probs = probabilities([current],qs,nq,scale,compute_config,past=past)
                # Four queries are the loop messages. Only that edge of an
                # 8K chunk may use reduced storage. The expanded control
                # separates rounding from a fused gate's BF16 reader.
                store = os.getenv("INKLING_PROMPT_MESSAGE_STORE", "0") if nq == 4 and rows == 8192 else "0"
                if store not in ("0", "bf16", "expand"):
                    raise ValueError("Expected INKLING_PROMPT_MESSAGE_STORE=0, bf16 or expand")
                messages = weighted_rows((*self.entries, current), probs, offset=offset,
                                         compact_message=store != "0")
                if store == "expand":
                    return [ttnn.typecast(t, ttnn.float32) for t in messages]
                return messages
            entries = (*self.entries, self.normalized_partial(partial))
            probs = probabilities(entries, query, nq, scale, compute_config)
            return weighted_rows(entries, probs)
        entries = (*self.entries, self.normalized_partial(partial))
        # Keep each stored block normalized, then score all blocks in the same
        # row order as the reference. Broadcast a column of probabilities over
        # feature columns directly to avoid materializing [S,nq,D/32,32].
        packed = ttnn.reshape(ttnn.concat(entries, dim=0), (depth * rows, width))
        logits = ttnn.matmul(packed, query, compute_kernel_config=compute_config)
        scores = ttnn.reshape(ttnn.mul(logits, scale), (depth, rows, nq))
        exps = ttnn.exp(ttnn.sub(scores, ttnn.max(scores, dim=0, keepdim=True)))
        probs = ttnn.div(exps, ttnn.sum(exps, dim=0, keepdim=True))
        if os.getenv("INKLING_FUSED_BLOCK_MIX") == "1":
            from .kernels.prefill_mix import weighted_rows
            return weighted_rows(entries, probs)
        outputs = []
        for q in range(nq):
            result = None
            for k, state in enumerate(entries):
                column = ttnn.reshape(probs[k:k+1, :, q:q+1], (1, 1, rows, 1))
                term = ttnn.mul(state, column)
                result = term if result is None else ttnn.add(result, term)
            outputs.append(result)
        return outputs
