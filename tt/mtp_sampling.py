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
    hidden = read(engine.taps[-1]).reshape(engine.batch, engine.width, 2304)
    return hidden[slots, 0, :]


def anchor_logits(adapter, rows):
    """Re-run only the target head, preserving its BF16 cast, softcap and padding."""
    import ttnn

    model = adapter.model[0]
    hidden = final_rows(adapter._spec, rows, ttnn.to_torch)
    x = ttnn.from_torch(
        hidden.contiguous().view(1, 1, rows, 2304),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=model.mesh_device,
    )
    scores = ttnn.to_torch(model._head(x, row_major=True)).float()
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
        if not host:
            return committed, counts
        result = sample_anchors(self, model_input, committed, counts, host)
        if not getattr(self, "_inkling_sampling_reported", False):
            print("[inkling] MTP using vLLM host sampler for undrafted requests", flush=True)
            self._inkling_sampling_reported = True
        return result

    accept._inkling_sampled = True
    runner_cls._note_unspeculable_verify_rows = verify_rows
    runner_cls.walk_spec_acceptance = accept
    return True
