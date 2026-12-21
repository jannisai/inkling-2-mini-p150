# SPDX-License-Identifier: MIT
"""Inkling-2-Mini decoder layer (pre-loop, loop and post-loop variants) on the fused blocks.
Mirrors Inkling2Loop{Sliding,Full}[Loop]DecoderLayer:
    block_residual = h
    bases = attention_input(block_states, h)          # BAR, 1 query (sliding) / 3 queries (full); layer 0: identity
    [loop passes 2..3] bases = MessageGate(bases, messages)   for q, k, v
    q,k,v = RMSNorm_*(bases)
    attn = Attention(q, k, v, cache)                   # fused paged SDPA in decode, unfused exact path in prefill
    h = post_attention_convolution(attn)               # static sconv / sqrt(5)
    residual = h;  boundary: stack.push(block_residual)  else: residual = block_residual + h
    h = mlp_input(stack, residual)                     # BAR (partial IS the residual stream)
    [loop passes 2..3] h = MessageGate(h, mlp_message)
    h = MoE(RMSNorm(h).to(bf16));  h = post_mlp_convolution(h)
    out = residual + h
Loop layers run once per pass with SEPARATE per-pass state: attention conv states + KV cache binding and the
two post convolutions (HF's `cache_offset` semantics). Projection weights are shared across passes."""
import os

import torch
import ttnn
from .attention import Attention
from .attention.config import AttentionConfig
from .attention.operations import ShortConvolution, RMSNorm
from .experts import Experts
from .experts.config import ExpertConfig
from .block_attention import BlockAttentionResidual
from .message_gate import MessageGate
from . import block_attention as _ba


class _PassState:
    """Per-pass objects: attention (own conv states + cache binding) and the two post convolutions."""
    def __init__(self, attn, post_attn_conv, post_mlp_conv):
        self.attn, self.post_attn_conv, self.post_mlp_conv = attn, post_attn_conv, post_mlp_conv


class InklingDecoderLayer:
    def __init__(self, mesh_device, state_dict, args, layer_idx, tensor_cache_path=None):
        cfg = args.text_config
        self.mesh_device = mesh_device
        self.args = args
        self.layer_idx = layer_idx
        self.D = cfg.hidden_size
        self.eps = float(cfg.rms_norm_eps)
        self.is_sliding = cfg.layer_types[layer_idx] == "sliding_attention"
        self.is_loop = args.loop_start <= layer_idx < args.loop_end
        self.is_block_boundary = layer_idx % cfg.n_layers_per_attn_res_block == 0
        sd = lambda name: state_dict[name]
        nq = 1 if self.is_sliding else 3
        self.attention_input = BlockAttentionResidual(mesh_device, sd("attention_input.query"), nq) if layer_idx > 0 else None
        self.mlp_input = BlockAttentionResidual(mesh_device, sd("mlp_input.query"), 1)
        attn_cfg = AttentionConfig(is_sliding=self.is_sliding, hidden_size=cfg.hidden_size, num_heads=cfg.swa_num_attention_heads if self.is_sliding else cfg.num_attention_heads,
                                   num_kv_heads=cfg.swa_num_key_value_heads if self.is_sliding else cfg.num_key_value_heads,
                                   head_dim=cfg.swa_head_dim if self.is_sliding else cfg.head_dim,
                                   qk_l2_clip_threshold=cfg.qk_l2_clip_threshold, rel_l2_clip_threshold=cfg.rel_l2_clip_threshold, d_rel=cfg.d_rel,
                                   rel_extent=cfg.rel_extent, sliding_window=cfg.sliding_window_size, log_scaling_alpha=cfg.log_scaling_alpha,
                                   log_scaling_n_floor=cfg.log_scaling_n_floor, rms_norm_eps=cfg.rms_norm_eps, cache_dtype=args.cache_dtype)
        self.attn = Attention(mesh_device, state_dict, "self_attn", attn_cfg, layer_idx, tensor_cache_path=tensor_cache_path,
                             max_seq_len=args.max_seq_len)
        exp_cfg = ExpertConfig(hidden_size=cfg.hidden_size, intermediate_size=cfg.intermediate_dim, num_experts=cfg.n_routed_experts,
                               num_experts_per_tok=cfg.num_experts_per_tok, gate_softcap=cfg.mlp_gate_softcap, up_softcap=cfg.mlp_up_softcap,
                               route_scale=cfg.route_scale)
        self.mlp = Experts(mesh_device, exp_cfg, state_dict, prefix="mlp", weight_dtype=args.expert_dtype,
                           tensor_cache_path=tensor_cache_path)
        if self.is_sliding:
            self.ln_q = RMSNorm(mesh_device, sd("input_layernorm.weight"), self.eps); self.ln_k = self.ln_v = self.ln_q
        else:
            self.ln_q = RMSNorm(mesh_device, sd("q_input_layernorm.weight"), self.eps)
            self.ln_k = RMSNorm(mesh_device, sd("k_input_layernorm.weight"), self.eps)
            self.ln_v = RMSNorm(mesh_device, sd("v_input_layernorm.weight"), self.eps)
        self.ln_mlp = RMSNorm(mesh_device, sd("post_attention_layernorm.weight"), self.eps)
        post_attn = ShortConvolution(mesh_device, sd("post_attention_convolution.conv1d.weight"), layer_idx, 2)
        post_mlp = ShortConvolution(mesh_device, sd("post_mlp_convolution.conv1d.weight"), layer_idx, 3)
        self.build_row_tail(sd, (post_attn, post_mlp))        # before the forks: the passes share the taps
        if self.is_loop:
            self.q_gate = MessageGate(mesh_device, state_dict, "q_message_gate", self.eps)
            self.k_gate = MessageGate(mesh_device, state_dict, "k_message_gate", self.eps)
            self.v_gate = MessageGate(mesh_device, state_dict, "v_message_gate", self.eps)
            self.mlp_gate = MessageGate(mesh_device, state_dict, "mlp_message_gate", self.eps)
            n_passes = args.num_passes
        else:
            n_passes = 1
        self.passes = [_PassState(self.attn, post_attn, post_mlp)]
        for _ in range(1, n_passes):
            self.passes.append(_PassState(self.attn.fork(), post_attn.fork(), post_mlp.fork()))

    def build_row_tail(self, weights, convolutions):
        """Constants of the fused row chains (kernels/row_tail.py) in their worker-span layout: the taps of both post
        convolutions, the scaled queries of the one-query mixes, the weights of the norms behind them. About 0.2 MB
        of DRAM per layer. Built at construction: device tensors must exist before a decode trace is captured."""
        from .kernels import row_tail
        self.row_tail = row_tail.buildable(self.mesh_device, self.D) and all(conv.k == 4 for conv in convolutions)
        if not self.row_tail:
            return
        for conv in convolutions:
            conv.attach_tail()
        self.mlp_input.attach_tail()
        self.ln_mlp.attach_tail(weights("post_attention_layernorm.weight"))
        if self.is_sliding and self.attention_input is not None:
            self.attention_input.attach_tail()
            self.ln_q.attach_tail(weights("input_layernorm.weight"))

    def forward(self, h, block_states, p, decode_ctx=None, prefill_ctx=None, messages=None, n_real=None, cache_heads_first=False,
                follow=None):
        """h: [1,1,S,D] f32 (layer input = block_residual); block_states: prefill stack, packed decode stack, DecodeRows, or None.
        decode_ctx: (cur_pos, page_table, shared) — device tensors plus the per-step dict the attentions share;
        prefill_ctx: ((e_idx, valid), attention_mask) device tensors; n_real: real tokens of a padded prefill.
        messages: None or 4 x [1,1,S,D] (loop passes 2..3). follow: decode only, (layer, has messages) of the next
        visit when that visit takes this one's output and residual states, else None (see expert_tail).
        Returns (out [1,1,S,D] f32, new_block_states or None, (k, v) processed K/V for the cache in prefill / None
        in decode)."""
        P = self.passes[p]
        q_h, k_h, v_h = self.attention_inputs(h, block_states, messages)
        trim = (decode_ctx is None and h.shape[-2] >= 2048
                and isinstance(block_states, _ba.prefill_depth.PrefillBlockBank)
                and os.getenv("INKLING_TRIM_PROMPT_ROWS") == "1")
        if trim and not self.is_block_boundary:
            # At a block boundary append() still needs the normalized row.
            block_states.norm_cache.clear()
        if decode_ctx is not None:
            attn_out = P.attn.decode(q_h, k_h, v_h, decode_ctx[0], decode_ctx[1], shared=decode_ctx[2])
            kv = None
        else:
            if isinstance(messages, _ba.prefill_depth.VisitMessages):
                messages.consumed_inputs()
            cache_layout = {"cache_heads_first": True} if cache_heads_first else {}
            attn_out, kv = P.attn.prefill(q_h, k_h, v_h, prefill_ctx[0], prefill_ctx[1], n_real=n_real, **cache_layout)
            if trim or (h.shape[-2] >= 8192 and os.getenv("INKLING_PROMPT_RECYCLE") == "1"):
                # The three normalized BF16 inputs can each occupy 36 MiB.
                del q_h, k_h, v_h
            if trim:
                mlp_in, residual, update = self.prepare_mlp(h, block_states, p, attn_out, None, messages, n_real)
                del attn_out
                if isinstance(messages, _ba.prefill_depth.VisitMessages):
                    messages.clear()
                bank = block_states if update is None else update
                # The next layer's residual is a new allocation. Releasing
                # this lookup leaves the immutable history and scores intact.
                bank.norm_cache.clear()
                block_states.norm_cache.clear()
                done = self.finish_mlp(p, self.mlp(mlp_in), residual, None, n_real, bank=bank, follow=follow)
                return done, update, kv
        return self.after_attention(h, block_states, p, attn_out, decode_ctx, messages, n_real, kv, follow=follow)

    def group_attention_norm(self, block_residual):
        return (os.getenv("INKLING_DECODE_GROUP_NORM") == "1" and tuple(block_residual.shape) == (1,1,1,2304)
                and os.getenv("INKLING_DECODE_NORM_PACK") == "1" and os.getenv("INKLING_DECODE_CONTROLLER") == "1"
                and all(n._rownorm is not None for n in (self.ln_q, self.ln_k, self.ln_v)))

    def attention_inputs(self, block_residual, block_states, messages, *, mixed=None, normalized=None, defer_norm=False):
        if (mixed is None and not defer_norm and messages is None and self.is_sliding
                and isinstance(block_states, _ba.DecodeRows)):
            ready = block_states.normed(block_residual, self.ln_q)     # the previous visit's row chain went this far
            if ready is not None:
                return ready, ready, ready
        if mixed is not None:
            bases = mixed if len(mixed) == 3 else [mixed[0]] * 3
        elif self.attention_input is None:
            bases = [block_residual, block_residual, block_residual]
        else:
            if messages is None and isinstance(block_states, _ba.prefill_depth.PrefillBlockBank):
                parts = self.attention_input.rows(block_states, block_residual, norm_next=True)
            else:
                parts = self.attention_input.rows(block_states, block_residual)
            bases = parts if len(parts) == 3 else [parts[0]] * 3
        bf16 = ttnn.bfloat16                                          # the projections take bf16 inputs (HF numerics)
        gates = []
        if messages is not None:
            m_q, m_k, m_v, _ = messages
            gates = [(self.q_gate, bases[0], m_q, self.ln_q), (self.k_gate, bases[1], m_k, self.ln_k),
                     (self.v_gate, bases[2], m_v, self.ln_v)]
        grouped = self.group_attention_norm(block_residual)
        if grouped and gates:
            from .kernels.rownorm import normalize_many
            from .attention.operations import _rownorm_unweighted
            if normalized is None:
                unique = {id(x): x for _, b, m, _ in gates for x in (b, m)}
                normalized = self.known_units(block_states, gates, messages)
                missing = [x for key, x in unique.items() if key not in normalized]
                if missing:
                    unweighted = [_rownorm_unweighted(x, gates[0][0].eps) for x in missing]
                    normalized.update(zip(map(id, missing), normalize_many(missing, unweighted, ttnn.float32)))
            if not defer_norm:
                fused = gate_group_rows(gates, normalized)
                if fused is not None:
                    return fused
            grouped_controller = os.getenv("INKLING_DECODE_CONTROLLER_TRIPLET") == "1"
            grouped_projection = os.getenv("INKLING_DECODE_MESSAGE_TRIPLET") == "1"
            grid = block_residual.device().compute_with_storage_grid_size()
            if (grouped_controller or grouped_projection) and grid.x * grid.y >= 108:
                from .kernels.controller_triplet import project
                from .kernels.message_project import apply, apply_many
                from .kernels.rowproj import RowProj
                pairs = [(normalized[id(b)], normalized[id(m)]) for _, b, m, _ in gates]
                if grouped_controller:
                    controllers = project(pairs, [g.w_down for g, _, _, _ in gates])
                else:
                    projector = RowProj(block_residual.device(), 4608, 64, fp32_inputs=True)
                    controllers = [projector.two_rows(*pair, g.w_down) for pair, (g, _, _, _) in zip(pairs, gates)]
                inputs = [(c, g.w_forget, g.w_msg, b, m) for c, (g, b, m, _) in zip(controllers, gates)]
                if grouped_projection:
                    short_reads = os.getenv("INKLING_DECODE_MESSAGE_SHORT_IO") == "1"
                    bases = apply_many(inputs, gates[0][0].ck, row_io=short_reads)
                else:
                    bases = [apply(*group, g.ck) for group, (g, _, _, _) in zip(inputs, gates)]
            else:
                bases = [g(b, m, normalized=(normalized[id(b)], normalized[id(m)])) for g, b, m, _ in gates]
        if defer_norm:
            assert grouped
            norms = (self.ln_q._rownorm, self.ln_k._rownorm, self.ln_v._rownorm)
            if not gates and bases[1] is bases[0] and bases[2] is bases[0]:
                return [(bases[0], norms[0])] * 3
            return list(zip(bases, norms))
        if grouped and (gates or bases[1] is not bases[0] or bases[2] is not bases[0]):
            from .kernels.rownorm import normalize_many
            return tuple(normalize_many(bases,[n._rownorm for n in (self.ln_q,self.ln_k,self.ln_v)],ttnn.bfloat16))
        if gates and gates[0][0].local_norm(gates[0][1]):
            # Consume the temporary before asking for the next
            # controller. Only the three normalized BF16 rows persist.
            if block_residual.shape[-2] >= 4096 and os.getenv("INKLING_FUSED_MESSAGE_ROW", "0") != "0":
                def gated(g, b, m, norm):
                    y = g.prompt_norm(b, m, norm)
                    return y if y is not None else norm(g(b, m, local=True), out_dtype=bf16)
                return tuple(gated(*entry) for entry in gates)
            return tuple(norm(g(b, m, local=True), out_dtype=bf16) for g, b, m, norm in gates)
        if gates:
            bases = [g(b, m) for g, b, m, _ in gates]
        q_h = self.ln_q(bases[0], out_dtype=bf16)
        if bases[1] is bases[0] and bases[2] is bases[0]:        # sliding layers: one norm feeds q, k and v
            k_h = v_h = q_h
        else:
            k_h = self.ln_k(bases[1], out_dtype=bf16); v_h = self.ln_v(bases[2], out_dtype=bf16)
        return q_h, k_h, v_h

    @staticmethod
    def known_units(block_states, gates, messages):
        """Unit-RMS rows a message visit need not compute (INKLING_ROW_TAIL_UNIT): the mix, from the row chain that
        made it, and the messages, from the pass's one program. Keyed like the gates' own table, by id of the row."""
        from .kernels import row_tail
        known, eps = {}, gates[0][0].eps
        if not row_tail.unit_enabled():
            return known
        if isinstance(block_states, _ba.DecodeRows):
            for _, base, _, _ in gates:
                unit = block_states.unit_of(base, eps)
                if unit is not None:
                    known[id(base)] = unit
        units = getattr(messages, "normalized", None)
        if units is not None and messages.eps == eps:
            known.update((id(message), unit) for (_, _, message, _), unit in zip(gates, units))
        return known

    def after_attention(self, block_residual, block_states, p, attn_out, decode_ctx, messages, n_real=None, kv=None,
                        follow=None, tail=True):
        h, residual, new_states = self.prepare_mlp(block_residual, block_states, p, attn_out, decode_ctx, messages, n_real,
                                                   tail=tail)
        if isinstance(messages, _ba.prefill_depth.VisitMessages):
            messages.clear()
        # INKLING_COMBINE_F32_ROW=1: the experts' sum comes as float32 rows of the bf16 values, which the row chain
        # takes without a typecast; any other path behind gets the bf16 rows back (exact).
        wide = (decode_ctx is not None and tail and os.getenv("INKLING_COMBINE_F32_ROW") == "1"
                and follow is not None and follow[0].is_sliding and getattr(self.mlp, "accepts_f32_rows", False))
        h = self.mlp(h, f32_rows=True) if wide else self.mlp(h)
        bank = new_states if new_states is not None else block_states
        return self.finish_mlp(p, h, residual, decode_ctx, n_real, bank=bank, follow=follow, wide=wide), new_states, kv

    @staticmethod
    def convolve_and_add(conv, inputs, skip, decode_ctx, n_real, *, bank=None):
        if (decode_ctx is not None and os.getenv("INKLING_DECODE_CONV_ADD") == "1" and conv.k == 4
                and inputs.shape[-2] == 1 and inputs.shape[-1] % 32 == 0):
            from .kernels.decode_conv import span
            conv._decode_form = "chain"
            if (os.getenv("INKLING_CONVOLVED_NORM") == "1" and isinstance(bank,_ba.DecodeRows)
                    and os.getenv("INKLING_DECODE_REUSE_BANK") == "1"
                    and os.getenv("INKLING_CONV_DISPATCH") == "shared" and inputs.shape[-1] == 2304):
                from .attention.operations import _rownorm_fits
                from .kernels.convolved_norm import normalize
                grid = inputs.device().compute_with_storage_grid_size()
                if grid.x*grid.y > 72 and _rownorm_fits(skip):
                    out, normalized = normalize(inputs,conv.state,conv.w_cur_s,conv.w_state_s,skip)
                    bank.remember(out,normalized)
                    return out
            return span(inputs, conv.state, conv.w_cur_s, conv.w_state_s, 1, skip)
        if decode_ctx is None and os.getenv("INKLING_CONV_RESIDUAL") == "1":
            return conv.with_residual(inputs, skip, False, n_real)
        return ttnn.add(skip, conv(inputs, decode_ctx is not None, n_real))

    def finish_mlp(self, p, h, residual, decode_ctx, n_real=None, *, bank=None, follow=None, wide=False):
        fused = self.expert_tail(p, h, residual, decode_ctx, bank, follow)
        if fused is not None:
            return fused
        if wide and h.dtype == ttnn.float32:
            h = ttnn.typecast(h, ttnn.bfloat16)                # the bf16 rows the other paths were built for
        return self.convolve_and_add(self.passes[p].post_mlp_conv,h,residual,decode_ctx,n_real,bank=bank)

    def attention_tail(self, block_residual, block_states, p, attn_out, decode_ctx, messages):
        """INKLING_ROW_TAIL=1, decode rows: the post-attention convolution with its residual, the mix over the
        residual states and, without messages, the norm in front of the experts as one program
        (kernels/row_tail.py) in place of four. With messages the program stops at the mix and the gate follows as
        before. Returns what prepare_mlp returns, or None when the rows are not the program's."""
        from .kernels import row_tail
        conv = self.passes[p].post_attn_conv
        skip = None if self.is_block_boundary else block_residual
        if (decode_ctx is None or not row_tail.enabled() or not getattr(self, "row_tail", False)
                or not isinstance(block_states, _ba.DecodeRows)
                or block_states.count + int(self.is_block_boundary) > row_tail.MAX_ENTRIES
                or not row_tail.fits(attn_out, *([] if skip is None else [skip]), *block_states.entries)):
            return None
        update = block_states.append(block_residual) if self.is_block_boundary else None
        bank = block_states if update is None else update
        if update is not None and not row_tail.fits(attn_out, *bank.entries):
            return None                                   # the caller appends again; the norm is the bank's cached row
        final = messages is None
        unit = not final and row_tail.unit_enabled()          # the gate's controller reads the mix with unit RMS
        conv._decode_form = "chain"
        residual, _, h, unit_row = row_tail.run(
            attn_out, conv.state, conv.tail_taps, self.mlp_input.tail_query, skip=skip, entries=bank.entries,
            weight=self.ln_mlp.tail_weight if final else None, eps=self.mlp_gate.eps if unit else self.ln_mlp.eps,
            out_dtype=ttnn.bfloat16, unit=unit)
        if not final:
            h = self.mlp_gate_input(h, messages, unit=unit_row)
        return h, residual, update

    def expert_tail(self, p, h, residual, decode_ctx, bank, follow):
        """INKLING_ROW_TAIL=1, decode rows, when the next visit takes this visit's output and residual states
        (follow = (its layer, whether it has messages)) and is a sliding layer: the post-MLP convolution with its
        residual, the output's norm as a residual state, the next layer's input mix and, without messages, its input
        norm as one program (kernels/row_tail.py) in place of four. The bank hands the rows on: its normalized()
        answers the next append, its mix() or normed() the next attention_inputs. Returns the layer output, or
        None when the rows are not the program's."""
        from .kernels import row_tail
        conv = self.passes[p].post_mlp_conv
        if (follow is None or decode_ctx is None or not row_tail.enabled() or not getattr(self, "row_tail", False)
                or os.getenv("INKLING_DECODE_REUSE_BANK") != "1" or not isinstance(bank, _ba.DecodeRows)
                or bank.count > row_tail.MAX_ENTRIES):
            return None
        layer, gated = follow
        mixer = layer.attention_input
        if (not layer.is_sliding or mixer is None or mixer.tail_query is None or layer.ln_q.tail_weight is None
                or tuple(h.shape) != (1, 1, 1, self.D) or not row_tail.fits(residual, *bank.entries)):
            return None
        x = h if h.dtype == ttnn.float32 else ttnn.typecast(h, ttnn.float32)
        if not row_tail.fits(x, residual, *bank.entries):
            return self.convolve_and_add(conv, x, residual, decode_ctx, None, bank=bank)
        unit = gated and row_tail.unit_enabled()               # the next visit's gates read the mix with unit RMS
        conv._decode_form = "chain"
        out, normalized, row, unit_row = row_tail.run(
            x, conv.state, conv.tail_taps, mixer.tail_query, skip=residual, entries=bank.entries,
            weight=None if gated else layer.ln_q.tail_weight, eps=layer.q_gate.eps if unit else layer.ln_q.eps,
            out_dtype=ttnn.bfloat16, normalized=True, unit=unit)
        if gated:
            bank.remember(out, normalized, mixed=(mixer.q_col, row), unit=(layer.q_gate.eps, unit_row) if unit else None)
        else:
            bank.remember(out, normalized, normed=(layer.ln_q, row))
        return out

    def prepare_mlp(self, block_residual, block_states, p, attn_out, decode_ctx, messages, n_real=None, convolved=None,
                    tail=True):
        """tail=False keeps the separate programs whatever INKLING_ROW_TAIL says: the row chain is measured for one
        decode stream, and the launches shared by several streams (after_attention_many) stay as they were."""
        if convolved is None and tail:
            fused = self.attention_tail(block_residual, block_states, p, attn_out, decode_ctx, messages)
            if fused is not None:
                return fused
        residual, bank, update = self.mlp_residual(block_residual, block_states, p, attn_out,
                                                   decode_ctx, n_real, convolved)
        if messages is None and isinstance(bank, _ba.prefill_depth.PrefillBlockBank):
            h = self.mlp_input.rows(bank, residual, norm_next=True)[0]
        else:
            h = self.mlp_input(bank, residual)
        return self.mlp_gate_input(h, messages), residual, update

    def mlp_residual(self, block_residual, block_states, p, attn_out, decode_ctx, n_real, convolved):
        P = self.passes[p]
        S = block_residual.shape[-2]
        new_block_states = None
        if self.is_block_boundary:
            residual = convolved if convolved is not None else P.post_attn_conv(attn_out, decode_ctx is not None, n_real)
            if isinstance(block_states, (_ba.DecodeRows, _ba.prefill_depth.PrefillBlockBank)):
                new_block_states = block_states.append(block_residual)
            elif decode_ctx is None and S > 1 and _ba._BS_KD:                 # prefill: stack as [K,1,S,D] (tiles over S x D,
                new_block_states = block_residual if block_states is None else \
                    ttnn.concat([block_states, block_residual], dim=0)   # no K padding waste, no reshaped views)
            else:                                                     # decode: [1,1,1,K*D] (K <= 7, padded to one tile)
                new_block_states = block_residual if block_states is None else ttnn.concat([block_states, block_residual], dim=-1)
            block_states = new_block_states
        else:
            residual = convolved if convolved is not None else self.convolve_and_add(
                P.post_attn_conv, attn_out, block_residual, decode_ctx, n_real, bank=block_states)
        if (decode_ctx is None and convolved is None and os.getenv("INKLING_RESULT_L1") == "1"
                and attn_out.memory_config() == ttnn.L1_MEMORY_CONFIG):
            # The caller keeps a Python reference until the visit returns.
            # Release this private projection just after the convolution.
            # Even the next depth mix can require the same L1 addresses.
            ttnn.deallocate(attn_out)
        return residual, block_states, new_block_states

    def mlp_gate_input(self, h, messages, unit=None):
        """unit: h with unit RMS when the program that made h supplied it (INKLING_ROW_TAIL_UNIT)."""
        m_mlp = messages[3] if messages is not None else None
        if messages is not None:
            units = getattr(messages, "normalized", None)
            known = units[3] if units is not None and messages.eps == self.mlp_gate.eps else None
            if (os.getenv("INKLING_GATE_GROUP") == "1" and os.getenv("INKLING_DECODE_CONTROLLER") == "1"
                    and tuple(h.shape) == (1, 1, 1, 2304)):
                from .attention.operations import rms_norm_fused
                unit_h = unit if unit is not None else rms_norm_fused(h, self.mlp_gate.eps)
                unit_m = known if known is not None else rms_norm_fused(m_mlp, self.mlp_gate.eps)
                fused = gate_group_rows([(self.mlp_gate, h, m_mlp, self.ln_mlp)], {id(h): unit_h, id(m_mlp): unit_m})
                if fused is not None:
                    return fused[0]
            if h.shape[-2] >= 4096 and os.getenv("INKLING_FUSED_MESSAGE_ROW", "0") != "0":
                fused = self.mlp_gate.prompt_norm(h, m_mlp, self.ln_mlp)
                if fused is not None:
                    return fused
            h = self.mlp_gate(h, m_mlp, normalized=None if unit is None and known is None else (unit, known),
                              local=self.mlp_gate.local_norm(h))
        h = self.ln_mlp(h, out_dtype=ttnn.bfloat16)
        return h


def gate_group_rows(gates, normalized):
    """INKLING_GATE_GROUP=1: message gates of one decode visit and the norms behind them as one program
    (kernels/gate_group.py), or None. gates: (gate, h, message, norm) per gate; normalized: unit rows by id of the
    row, as the gates' own code keeps them. Read per call."""
    if os.getenv("INKLING_GATE_GROUP") != "1":
        return None
    from .kernels import gate_group
    eps = gates[0][3].eps
    jobs = []
    for gate, h, m, norm in gates:
        unit_h, unit_m = normalized.get(id(h)), normalized.get(id(m))
        if (gate.group is None or unit_h is None or unit_m is None or norm.eps != eps
                or not norm.by_rownorm(h, ttnn.bfloat16)):
            return None
        jobs.append((unit_h, unit_m, h, m, *gate.group, norm.w))
    if not gate_group.fits(jobs):
        return None
    return tuple(gate_group.run(jobs, eps))


def grouped_gate_rows(gates, units, rows, *, panels=None):
    """The message gates of a grouped visit and the norms behind them as fused programs in place of the controller,
    projection and norm programs of all rows; None where the switches or the rows do not allow them. Read per call:
    INKLING_GROUP_GATE_PROGRAM=1: every row count, as gate_rows programs (kernels/gate_rows.py: one program for the
    visit's gates of up to 16 rows, each gate's weights read once for all rows); else INKLING_GROUP_GATE_ROWS=N: at
    most N rows, as the one-request path's gate_group programs (three gates a program: the MLP gates of up to three
    rows, a row's q, k and v gates). gates: per row its gates in order, each (gate, h, message, norm); units: unit-RMS
    rows by id of the row. Returns the normed rows in the order of `gates`."""
    from .kernels import gate_rows
    program = gate_rows.enabled() and rows >= 2
    if not program and not 1 <= rows <= int(os.getenv("INKLING_GROUP_GATE_ROWS", "0") or 0):
        return None
    eps = gates[0][3].eps
    jobs = []
    for gate, h, m, norm in gates:
        unit_h, unit_m = units.get(id(h)), units.get(id(m))
        if (gate.group is None or unit_h is None or unit_m is None or norm.eps != eps
                or not norm.by_rownorm(h, ttnn.bfloat16)):
            return None
        jobs.append((unit_h, unit_m, h, m, *gate.group, norm.w))
    if program:
        kinds = len(jobs) // rows                     # the MLP gate, or the q, k and v gates
        if kinds * rows != len(jobs) or not 1 <= kinds <= 3:
            return None
        shared = [jobs[k][4:] for k in range(kinds)]
        if any(a is not b for i in range(rows) for k in range(kinds) for a, b in zip(jobs[i * kinds + k][4:], shared[k])):
            return None                               # rows of one visit share their gates' weights
        limit = gate_rows.wave_size()
        parts = [range(start, min(rows, start + limit)) for start in range(0, rows, limit)]
        groups = [[(shared[k], [jobs[i * kinds + k][:4] for i in part]) for k in range(kinds)] for part in parts]
        if not all(gate_rows.fits(group) for group in groups):
            return None
        if panels is not None and len(groups) == 1:
            if kinds == 1:
                return gate_rows.run_router(groups[0], eps, panels)
            return gate_rows.run(groups[0], eps, outputs=panels, packed=True)
        outputs = [[None] * rows for _ in range(kinds)]
        for part, group in zip(parts, groups):
            for k, outs in enumerate(gate_rows.run(group, eps)):
                for i, out in zip(part, outs):
                    outputs[k][i] = out
        return [outputs[k][i] for i in range(rows) for k in range(kinds)]
    from .kernels import gate_group
    chunks = [jobs[i:i + 3] for i in range(0, len(jobs), 3)]
    if not all(gate_group.fits(chunk) for chunk in chunks):
        return None
    return [row for chunk in chunks for row in gate_group.run(chunk, eps)]


def gate_mlp_rows(visits, hidden, units=None, *, panels=None):
    """units: the hidden rows with unit RMS where the program that made them supplied them (attention_tails)."""
    layers = [visit[0] for visit in visits]
    messages = [visit[5][3] if visit[5] is not None else None for visit in visits]
    units = units or [None] * len(hidden)
    if (os.getenv("INKLING_STREAM_NORM") != "1" or os.getenv("INKLING_DECODE_NORM_PACK") != "1"
            or not all(layer.ln_mlp._rownorm is not None for layer in layers)):
        return [layer.mlp_gate_input(h, visit[5], unit=u) for layer, h, visit, u in zip(layers, hidden, visits, units)]
    from .attention.operations import _rownorm_unweighted
    from .kernels.rownorm import normalize_many
    if messages[0] is not None:
        rows = [row for pair in zip(hidden, messages) for row in pair]
        # The messages' unit rows where the pass's one program made them (Messages.normalized, unit_rows).
        message_units = [visit[5].normalized[3] if getattr(visit[5], "normalized", None) is not None
                         and visit[5].eps == layer.mlp_gate.eps else None for visit, layer in zip(visits, layers)]
        known = [value for pair in zip(units, message_units) for value in pair]
        missing = [i for i, value in enumerate(known) if value is None]
        normalized = list(known)
        if missing:
            norms = [_rownorm_unweighted(rows[i], layers[i//2].mlp_gate.eps) for i in missing]
            for i, value in zip(missing, normalize_many([rows[i] for i in missing], norms, ttnn.float32)):
                normalized[i] = value
        fused = grouped_gate_rows([(layer.mlp_gate, h, m, layer.ln_mlp) for layer, h, m in zip(layers, hidden, messages)],
                                  {id(row): value for row, value in zip(rows, normalized)}, len(hidden),
                                  **({"panels": panels} if panels is not None else {}))
        if fused is not None:
            return fused
        shared = None
        if os.getenv("INKLING_STREAM_MESSAGE_CONTROLLER") == "1":
            from .kernels.request_messages import gated_rows
            requests = [[(layer.mlp_gate,h,m,*normalized[2*i:2*i+2])]
                        for i,(layer,h,m) in enumerate(zip(layers,hidden,messages))]
            shared = gated_rows(requests)
        if shared is None:
            hidden = [layer.mlp_gate(h, m, normalized=normalized[2*i:2*i+2])
                      for i, (layer, h, m) in enumerate(zip(layers, hidden, messages))]
        else:
            hidden = [r[0] for r in shared]
    return normalize_many(hidden, [layer.ln_mlp._rownorm for layer in layers], ttnn.bfloat16)


def convolve_rows(operators, rows, skips):
    """The short convolutions of several decode rows (INKLING_STREAM_CONV): one program for rows of different
    sequences (decode_conv.request_rows). Rows of one sequence share their convolution's history: one program a
    wave of rows (multi_stream.depth_waves), the waves in order, so that each row's inputs follow the rows before it
    as in one-row steps."""
    from .kernels.decode_conv import request_rows
    from .sequence_rows import depth_waves, row_depths

    if os.getenv("INKLING_STATIC_ROWS") == "1":
        from .kernels import conv_rows
        result = conv_rows.post(operators, rows, skips)
        if result is not None:
            for op in operators:
                op._decode_form = "chain"
            return result

    result = [None] * len(rows)
    for wave in depth_waves(row_depths(operators)) or [list(range(len(rows)))]:
        done = request_rows([rows[i] for i in wave], [operators[i].state for i in wave],
                            [operators[i].w_cur_s for i in wave], [operators[i].w_state_s for i in wave],
                            None if skips is None else [skips[i] for i in wave])
        for i, row in zip(wave, done):
            result[i] = row
    for op in operators:
        op._decode_form = "chain"
    return result


def attention_tails(visits, outputs, *, router_panel=None):
    """INKLING_GROUP_ROW_TAIL=1 with INKLING_ROW_TAIL=1, decode rows: what attention_tail does for one request, for
    the rows of every request of a visit in one program (row_tail.run_many) in place of four (the convolution, the
    norm of the residual, the mix, the norm in front of the experts or, with messages, the mix's unit form). Rows of
    one sequence (MTP verification: one convolution history) convolve with the rows before them. Returns
    ([(h, residual, update)], the mixes' unit rows or None), or None when the rows are not the program's."""
    from .kernels import row_tail
    if os.getenv("INKLING_GROUP_ROW_TAIL") != "1" or not row_tail.enabled():
        return None
    first, _, first_bank, p0, _, messages0 = visits[0]
    convs = [layer.passes[p].post_attn_conv for layer, _, _, p, _, _ in visits]
    if (not getattr(first, "row_tail", False) or not isinstance(first_bank, _ba.DecodeRows)
            or first_bank.count + int(first.is_block_boundary) > row_tail.MAX_ENTRIES
            or getattr(convs[0], "tail_taps", None) is None or first.mlp_input.tail_query is None
            or (messages0 is None and first.ln_mlp.tail_weight is None)
            or not row_tail.consecutive([conv.state for conv in convs])):
        return None
    for (layer, h, bank, p, ctx, messages), out, conv in zip(visits, outputs, convs):
        skip = None if layer.is_block_boundary else h
        if (ctx is None or layer.mlp_input is not first.mlp_input or layer.ln_mlp is not first.ln_mlp
                or layer.is_block_boundary != first.is_block_boundary or (messages is None) != (messages0 is None)
                or getattr(conv, "tail_taps", None) is not convs[0].tail_taps
                or not isinstance(bank, _ba.DecodeRows) or bank.count != first_bank.count
                or not row_tail.fits(outputs[0], out, *([] if skip is None else [skip]), *bank.entries)):
            return None
    if (first.is_block_boundary and os.getenv("INKLING_GROUP_OUTER_NORMS") == "1"
            and os.getenv("INKLING_DECODE_REUSE_BANK") == "1"):
        _ba.normalized_partials([v[2] for v in visits], [v[1] for v in visits], first.D)
    updates = [bank.append(h) if layer.is_block_boundary else None for layer, h, bank, *_ in visits]
    banks = [update if update is not None else visit[2] for visit, update in zip(visits, updates)]
    if not all(row_tail.fits(outputs[0], *bank.entries) for bank in banks):
        return None                                   # the caller appends again; the norm is the bank's cached row
    final = messages0 is None
    unit = not final and row_tail.unit_enabled()          # the gate's controller reads the mix with unit RMS
    for conv in convs:
        conv._decode_form = "chain"
    mirror = os.getenv("INKLING_TAIL_SPANS") == "1"
    masks = [row_tail.mirror_mask(b, None if first.is_block_boundary else visit[1])
             for b, visit in zip(banks, visits)] if mirror else None
    results = row_tail.run_many(
        [(out, conv.state, None if first.is_block_boundary else h, bank.entries)
         for (_, h, *_), out, conv, bank in zip(visits, outputs, convs, banks)],
        convs[0].tail_taps, first.mlp_input.tail_query, weight=first.ln_mlp.tail_weight if final else None,
        eps=first.mlp_gate.eps if unit else first.ln_mlp.eps, out_dtype=ttnn.bfloat16, unit=unit, mirrors=masks,
        **({"router_panel": router_panel} if final and router_panel is not None else {}))
    if mirror:
        for bank, (res, _, _, _) in zip(banks, results):
            bank._tail_skip = res
    prepared = [(h, residual, update) for (residual, _, h, _), update in zip(results, updates)]
    return prepared, ([u for *_, u in results] if unit else None)


def expert_tails(visits, projected, residuals, updates, follows):
    """INKLING_GROUP_ROW_TAIL=1 with INKLING_ROW_TAIL=1, decode rows: what expert_tail does for one request, for the
    rows of every request of a visit in one program (row_tail.run_many): the convolution behind the experts with its
    residual, the output's norm as a residual state, the next visit's input mix and, without messages, its input
    norm, when every request's next visit is the same sliding layer taking this visit's output. The banks keep what
    the next visit needs (multi_stream.tail_inputs and mix_request_banks hand it out). follows: per request the
    (layer, has messages) the model set for its next visit. Returns after_attention_many's replies, or None."""
    from .kernels import row_tail
    if (os.getenv("INKLING_GROUP_ROW_TAIL") != "1" or not row_tail.enabled() or follows is None
            or os.getenv("INKLING_DECODE_REUSE_BANK") != "1" or any(f is None for f in follows)):
        return None
    nexts, gated = [f[0] for f in follows], follows[0][1]
    first, following = visits[0][0], nexts[0]
    mixer = following.attention_input
    if (not getattr(first, "row_tail", False) or not following.is_sliding or mixer is None
            or mixer.tail_query is None or following.ln_q.tail_weight is None):
        return None
    convs = [layer.passes[p].post_mlp_conv for layer, _, _, p, _, _ in visits]
    if getattr(convs[0], "tail_taps", None) is None or not row_tail.consecutive([conv.state for conv in convs]):
        return None
    banks = [update if update is not None else visit[2] for visit, update in zip(visits, updates)]
    for (layer, _, _, _, ctx, _), x, residual, bank, conv, nxt, follow in zip(visits, projected, residuals, banks,
                                                                              convs, nexts, follows):
        if (ctx is None or follow[1] != gated or nxt.attention_input is not mixer or nxt.ln_q is not following.ln_q
                or not nxt.is_sliding
                or getattr(conv, "tail_taps", None) is not convs[0].tail_taps
                or not isinstance(bank, _ba.DecodeRows) or bank.count != banks[0].count
                or bank.count > row_tail.MAX_ENTRIES or tuple(x.shape) != (1, 1, 1, layer.D)
                or not row_tail.fits(residuals[0], residual, *bank.entries)):
            return None
    xs = [x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32) for x in projected]
    if not all(row_tail.fits(residuals[0], x) for x in xs):
        return None
    unit = gated and row_tail.unit_enabled()               # the next visit's gates read the mix with unit RMS
    for conv in convs:
        conv._decode_form = "chain"
    mirror = os.getenv("INKLING_TAIL_SPANS") == "1"
    masks = [row_tail.mirror_mask(b, skip) for b, skip in zip(banks, residuals)] if mirror else None
    qkv_panel = None
    if (not gated and os.getenv("INKLING_TAIL_QKV") == "1"
            and os.getenv("INKLING_QKV_SRAM") == "1" and os.getenv("INKLING_GROUP_DENSE_STREAM") == "1"
            and 2 <= len(visits) <= min(16, row_tail.most_rows(xs[0].device()))):
        from .kernels.slot_row_transfer import projection_rows
        qkv_panel = projection_rows(xs[0].device(), len(visits), 2304)
    results = row_tail.run_many(
        [(x, conv.state, residual, bank.entries) for x, conv, residual, bank in zip(xs, convs, residuals, banks)],
        convs[0].tail_taps, mixer.tail_query, weight=None if gated else following.ln_q.tail_weight,
        eps=following.q_gate.eps if unit else following.ln_q.eps, out_dtype=ttnn.bfloat16, normalized=True, unit=unit,
        mirrors=masks, router_panel=qkv_panel)
    if mirror:
        for bank, (res, norm, _, _) in zip(banks, results):
            bank._tail_skip = res
            bank._tail_normalized = norm
    replies = []
    for (out, normalized, row, unit_row), bank, update in zip(results, banks, updates):
        if gated:
            bank.remember(out, normalized, mixed=(mixer.q_col, row),
                          unit=(following.q_gate.eps, unit_row) if unit else None)
        else:
            if qkv_panel is None:
                bank.remember(out, normalized, normed=(following.ln_q, row))
            else:
                bank.remember(out, normalized)
                bank._tail_projection = (row, len(replies), out, following.ln_q)
        replies.append((out, update, None))
    return replies


def prepare_expert_rows(visits, outputs, *, deferred=None, router_panel=None):
    """Finish an attention wave, retaining independent expert inputs and history updates."""
    convolve = convolve_rows

    passes = [layer.passes[p] for layer, _, _, p, _, _ in visits]
    tails = attention_tails(visits, outputs, **({"router_panel": router_panel} if router_panel is not None else {}))
    if tails is not None:
        prepared, units = tails
        residuals = [residual for _, residual, _ in prepared]
        if visits[0][5] is not None:                  # messages: the gates and the norm behind the mixes
            if deferred is not None and units is not None:
                # The row tail already owns a separate output per request.
                # Defer the gate until its second wave has finished as well.
                deferred.append((visits, units))
            else:
                dst = [[router_panel]] if router_panel is not None else None
                gated = gate_mlp_rows(visits, [h for h, _, _ in prepared], units=units,
                                      **({"panels": dst} if dst is not None else {}))
                if dst is not None and gated is dst:
                    gated = [router_panel] * len(visits)
                prepared = [(h, residual, update) for h, (_, residual, update) in zip(gated, prepared)]
    else:
        skips = None if visits[0][0].is_block_boundary else [visit[1] for visit in visits]
        residuals = convolve([p.post_attn_conv for p in passes], outputs, skips)
        if os.getenv("INKLING_STREAM_MLP_BANK") == "1":
            states = [layer.mlp_residual(h, bank, p, out, ctx, None, res)
                      for (layer, h, bank, p, ctx, _), out, res in zip(visits, outputs, residuals)]
            banks = [bank for _, bank, _ in states]
            mixed = _ba.mix_request_banks([visit[0].mlp_input for visit in visits], banks, residuals)
            layers = [v[0] for v in visits]
            hidden = ([group[0] for group in mixed] if mixed is not None else
                      [layer.mlp_input(bank, res) for layer, bank, res in zip(layers, banks, residuals)])
            gated = gate_mlp_rows(visits, hidden)
            prepared = [(h, res, update) for h, (res, _, update) in zip(gated, states)]
        else:
            prepared = [layer.prepare_mlp(h, bank, p, out, ctx, msg, convolved=res, tail=False)
                        for (layer, h, bank, p, ctx, msg), out, res in zip(visits, outputs, residuals)]
    rows = [row for row, _, _ in prepared]
    return rows, residuals, prepared, passes


def finish_expert_rows(visits, projected, state, follows):
    """Apply one wave of the residual path after the shared expert projection."""
    _, residuals, prepared, passes = state
    convolve = convolve_rows
    replies = expert_tails(visits, projected, residuals, [update for _, _, update in prepared], follows)
    if replies is not None:
        return replies
    final = convolve([p.post_mlp_conv for p in passes], projected, residuals)
    return [(row, bank, None) for row, (_, _, bank) in zip(final, prepared)]


def after_attention_many(visits, outputs, follows=None):
    """Share bank-packed expert projections across adjacent pairs of independent decode slots. follows: per request
    the (layer, has messages) of its next visit, for expert_tails."""
    from .experts.decode import can_pair_experts, grouped_request_experts, paired_experts

    expert = visits[0][0].mlp
    mode = os.getenv("INKLING_STREAM_PAIR_EXPERTS", "0")
    pair_gates = mode in ("gate", "both", "1")
    # The grouped expert programs take 4 or 8 requests; with INKLING_GROUP_EXPERT_ALL_COUNTS=1 every count from 2 to 16
    # (gate/up, packed activation and down take up to 16 since decode60 round 17).
    counted = len(visits) in (4, 8) or (2 <= len(visits) <= 16 and os.getenv("INKLING_GROUP_EXPERT_ALL_COUNTS") == "1")
    group_down = counted and os.getenv("INKLING_GROUP_EXPERT_DOWN") == "1"
    gate_workers = int(os.getenv("INKLING_GROUP_EXPERT_GATE") or "0") if counted else 0
    if gate_workers == 1:
        gate_workers = 64
    if gate_workers not in (0, 32, 64):
        raise ValueError("INKLING_GROUP_EXPERT_GATE must be 0, 1, 32 or 64")
    group_requests = bool(gate_workers or group_down)
    if (len(visits) > 1 and os.getenv("INKLING_STREAM_CONV") == "1" and
            _slot_conv_eligible(visits, outputs)):
        eligible = ((pair_gates or group_requests) and all(visit[0].mlp is expert for visit in visits)
                    and can_pair_experts(expert))
        routing = (eligible and pair_gates and os.getenv("INKLING_STREAM_ROUTER") == "1"
                   and os.getenv("INKLING_ROUTER_SPLIT_READ") == "1" and os.getenv("INKLING_DECODE_ROUTER_PROJ") == "1"
                   and os.getenv("INKLING_DECODE_ROUTE_TAIL") == "1")
        target = None
        if routing and group_down and gate_workers:
            mode_name = "INKLING_TAIL_ROUTER_PANEL" if visits[0][5] is None else "INKLING_MLP_ROUTER_PANEL"
            if os.getenv(mode_name) == "1":
                from .experts.decode import uses_router_panel
                from .kernels import row_tail
                from .kernels.request_expert_down import panel_memory
                dev = outputs[0].device()
                if len(visits) <= row_tail.most_rows(dev) and uses_router_panel(len(visits), gate_workers):
                    target = ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, 32, 2304)), ttnn.bfloat16,
                        ttnn.TILE_LAYOUT, dev, panel_memory("input", len(visits)))
        state = prepare_expert_rows(visits, outputs, **({"router_panel": target} if target is not None else {}))
        rows = state[0]
        projected = []
        if eligible:
            panel = routes = None
            # The producer may decline an output panel. In that case the
            # ordinary rows and gather remain authoritative.
            direct = target is not None and all(row is target for row in rows)
            if direct:
                from .experts.decode import route_prepared_panel
                panel = target
                routes = route_prepared_panel(expert, panel, len(rows))
            elif routing:
                from .experts.decode import grouped_routing, router_panel
                panel = router_panel(rows, gate_workers)
                routes = grouped_routing(expert, rows, panel=panel)
            # The grouped convolution behind takes float32 rows: the combines can write them (no typecasts).
            from .experts.decode import group_row_formats
            wide = group_row_formats()
            if group_requests:
                projected = grouped_request_experts(expert, None if direct else rows, pair_gates=pair_gates, routes=routes,
                    group_down=group_down, gate_workers=gate_workers, pair_down=mode in ("both", "1"), f32_rows=wide, panel=panel)
            else:
                for start in range(0, len(rows) - 1, 2):
                    pair_routes = routes[start:start+2] if routes is not None else None
                    projected.extend(paired_experts(expert, rows[start:start+2], gate_only=(mode == "gate"),
                                                    routes=pair_routes, f32_rows=wide))
        for i in range(len(projected), len(rows)):
            projected.append(visits[i][0].mlp(rows[i]))
        return finish_expert_rows(visits, projected, state, follows)

    if (len(visits) < 2 or not (pair_gates or group_requests)
            or not all(visit[0].mlp is expert for visit in visits) or not can_pair_experts(expert)):
        return [layer.after_attention(h, bank, p, out, ctx, msg, tail=False)
                for (layer, h, bank, p, ctx, msg), out in zip(visits, outputs)]

    if group_requests:
        prepared = [layer.prepare_mlp(h, bank, p, out, ctx, msg, tail=False)
                    for (layer, h, bank, p, ctx, msg), out in zip(visits, outputs)]
        projected = grouped_request_experts(expert, [row for row, _, _ in prepared], pair_gates=pair_gates,
            group_down=group_down, gate_workers=gate_workers, pair_down=mode in ("both", "1"))
        return [(layer.finish_mlp(p, result, residual, ctx), bank, None)
                for (layer, _, _, p, ctx, _), (_, residual, bank), result in zip(visits, prepared, projected)]

    replies = []
    for start in range(0, len(visits) - 1, 2):
        pair = visits[start:start+2]
        prepared = [layer.prepare_mlp(h, bank, p, out, ctx, msg, tail=False)
                    for (layer, h, bank, p, ctx, msg), out in zip(pair, outputs[start:start+2])]
        projected = paired_experts(expert, [row for row, _, _ in prepared], gate_only=(mode == "gate"))
        for (layer, _, _, p, ctx, _), (_, residual, bank), result in zip(pair, prepared, projected):
            replies.append((layer.finish_mlp(p, result, residual, ctx), bank, None))
    if len(visits) % 2:
        layer, h, bank, p, ctx, msg = visits[-1]
        replies.append(layer.after_attention(h, bank, p, outputs[-1], ctx, msg))
    return replies


def _slot_conv_eligible(visits, outputs):
    first = visits[0][0]
    if (os.getenv("INKLING_DECODE_CONV_ADD") != "1" or
            (first.is_block_boundary and os.getenv("INKLING_DECODE_CONV") != "1")):
        return False
    for (layer, h, _bank, p, ctx, _msg), row in zip(visits, outputs):
        a = layer.passes[p]
        if (ctx is None or layer.is_block_boundary != first.is_block_boundary or
                tuple(row.shape) != tuple(h.shape) or tuple(h.shape) != (1, 1, 1, h.shape[-1]) or
                h.shape[-1] % 32 or h.dtype != ttnn.float32 or
                any(conv.k != 4 for conv in (a.post_attn_conv, a.post_mlp_conv))):
            return False
    return True
