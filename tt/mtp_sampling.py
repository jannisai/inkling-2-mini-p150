# SPDX-License-Identifier: MIT
"""Host sampling of undrafted rows in the synchronous TT verification path.

The pinned runner suppresses proposals for a sampled row. Its verification
still returns an argmax on that row, even if the row has no draft. Inkling
saves the exact final normalized target activation for its drafter. Reapplying
the output head to that activation gives the ordinary vLLM sampler logits,
without another transformer pass or a second write to either cache.
"""

from functools import wraps


def final_rows(spec, rows, read):
    """Return the verified anchor in request order from single or packed taps."""
    import torch

    engine = getattr(spec, "engine", None)
    if engine is None:
        if rows != 1 or spec.pending is None:
            raise RuntimeError("Missing single-sequence verification state")
        return read(spec.pending.taps[-1]).reshape(-1, 2304)[:1]
    if not engine.pending:
        raise RuntimeError("No uncommitted target activation")
    if not hasattr(spec, "submitted"):
        if rows != 1:
            raise RuntimeError("Single verifier received multiple requests")
        taps = getattr(engine, "tail_taps", None)
        taps = taps if taps is not None else engine.taps
        return read(taps[-1]).reshape(-1, 2304)[:1]

    # Compaction can change physical slot ownership inside verify(). The
    # returned tensors have fixed physical stride even when fewer slots ran.
    slots = spec.submitted[:rows]
    if len(set(slots)) != rows or any(i < 0 or i >= engine.batch or not engine.live[i] for i in slots):
        raise RuntimeError("Sampling needs one live physical slot for each logical row")
    if engine.tail is not None:
        # Near the end of the context there may be no room for a padded block.
        return torch.stack([read(engine.tail[i][-1]).reshape(-1, 2304)[0] for i in slots])
    # The pooled single-stream verifier writes to its own tap storage.
    # This can also happen for physical slot zero on the first mixed
    # step after another request joins. The packed tap from the prior
    # step or the provisional narrow verification is then stale.
    solo = getattr(engine, "solo", None)
    if solo is not None and solo.pending:
        if 0 not in slots:
            raise RuntimeError("Missing physical slot zero for pending solo verification")
        anchor = read(solo.taps[-1]).reshape(-1, 2304)[0]
        if rows == 1:
            return anchor.unsqueeze(0)
        packed = read(engine.taps[-1]).reshape(engine.batch, engine.width, 2304)
        # Advanced indexing gives us a copy in request order.
        result = packed[slots, 0, :]
        result[slots.index(0)] = anchor
        return result
    if getattr(engine, "verified_slots", None) == 0:
        raise RuntimeError("No current verification taps for the sampled request")
    hidden = read(engine.taps[-1]).reshape(engine.batch, engine.width, 2304)
    return hidden[slots, 0, :]


def anchor_logits(adapter, rows):
    """Re-run only the target head, preserving its BF16 cast, softcap and padding."""
    import ttnn

    model = adapter.model[0]
    if getattr(model,"sample_lookup",None) is not None:
        from .target_words import anchor_targets
        result = anchor_targets(adapter._spec, rows)
        import os
        if os.getenv("INKLING_SAMPLE_RAW") != "audit":
            return adapter._vllm_width(result)
    else:
        result = None
    hidden = final_rows(adapter._spec, rows, ttnn.to_torch)
    x = ttnn.from_torch(
        hidden.contiguous().view(1, 1, rows, 2304),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=model.mesh_device,
    )
    scores = ttnn.to_torch(model._head(x, row_major=True)).float()
    if result is not None:
        import torch
        if not result.view(torch.int32).equal(scores.reshape(rows, 1, -1).view(torch.int32)):
            raise RuntimeError("Fallback target probabilities differ")
        return adapter._vllm_width(result)
    return adapter._vllm_width(scores.reshape(rows, 1, -1))


def sample_anchors(runner, step, committed, counts, chosen):
    """Replace only rows without proposals. Preserve greedy accepted prefixes."""
    rows = len(step.row_req_ids)
    if any(int(step.num_valid_drafts[i]) != 0 or int(counts[i]) != 1 for i in chosen):
        raise RuntimeError("Sampled request reached verification with a proposal")
    # Keep all rows in runner order. Generator keys, token history and
    # logits processor indices refer to this order even for a mixed batch.
    tokens, _ = runner._get_output_tokens(
        tt_out=runner.model.inkling_anchor_logits(rows),
        tt_log_probs=None,
        sampling_params=step.tt_sampling_params,
        model_input=step,
        batch_size_per_dp=[rows],
        perform_device_sampling=False,
        is_decode=True,
    )
    if len(tokens) != 1 or tuple(tokens[0].shape) != (rows, 1):
        raise RuntimeError("Expected one host-sampled anchor per live request")
    committed = committed.clone()
    committed[chosen, 0] = tokens[0][chosen, 0].to(committed.dtype)
    return committed, counts


def install(runner_cls):
    """Extend the pinned TT runner for Inkling's synchronous, one-lane MTP."""
    walk = runner_cls.walk_spec_acceptance
    if getattr(walk, "_inkling_sampled", False):
        return False
    note = runner_cls._note_unspeculable_verify_rows
    import os
    reserve = os.getenv("INKLING_ANSWER_RESERVE") == "1"
    if reserve:
        from .answer_reserve import apply as reserve_output

    def active(runner):
        return hasattr(runner.model, "inkling_anchor_logits") and runner.model._spec is not None

    @wraps(note)
    def verify_rows(self, row_req_ids):
        if not active(self):
            return note(self, row_req_ids)
        # The original warning applies to a verify whose argmax is committed.
        # These rows instead go through the host sampler before commit.
        return None

    @wraps(walk)
    def accept(self, model_input, argmax_ids):
        committed, counts = walk(self, model_input, argmax_ids)
        if not active(self):
            return committed, counts
        host = [i for i, r in enumerate(model_input.row_req_ids) if not self._request_is_speculable(r)]
        result = (committed, counts)
        if host:
            result = sample_anchors(self, model_input, committed, counts, host)
        if host and not getattr(self, "_inkling_sampling_reported", False):
            print("[inkling] MTP using vLLM host sampler for undrafted requests", flush=True)
            self._inkling_sampling_reported = True
        if reserve:
            result = reserve_output(self, model_input, *result)
        return result

    accept._inkling_sampled = True
    runner_cls._note_unspeculable_verify_rows = verify_rows
    runner_cls.walk_spec_acceptance = accept
    mode = os.getenv("INKLING_SAMPLE_TARGET", "")
    if mode:
        from .sample_target import install as target_sampling
        target_sampling(runner_cls, mode)
    return True
