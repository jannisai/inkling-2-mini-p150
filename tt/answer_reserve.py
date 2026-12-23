# SPDX-License-Identifier: MIT
"""One optional thinking boundary for greedy and sampled Inkling verification.

This runs before the synchronous acceptance block is published or passed into
the model's cache commit. Tokens already accepted remain immutable. If an open
thinking block reaches the requested limit, close it exactly once. Target and
draft resume with that delimiter as the new anchor.
"""
CLOSE = 200010
THINK = 200008
EOT = 200006
SPECIAL = 199998


def replacement(past, candidate, budget, reserve):
    """Return a zero-based position to replace, or None for the unmodified block."""
    if type(reserve) is not int or type(budget) is not int or not 8 <= reserve <= budget - 4:
        return None
    # The boundary token uses one position too. The full reservation will remain
    # for the model's next block, including its header and closing tokens.
    j = budget - reserve - 1 - len(past)
    if not 0 <= j < len(candidate):
        return None
    if candidate[j] in (CLOSE, EOT):
        return None
    for seq in (candidate[:j], past):
        for token in reversed(seq):
            if token >= SPECIAL:
                return j if token == THINK else None
    return None


def apply(runner, step, committed, counts):
    result, kept = committed, counts
    for row, rid in enumerate(step.row_req_ids):
        req = runner.requests.get(rid)
        params = getattr(req, 'sampling_params', None)
        extra = getattr(params, 'extra_args', None)
        if not extra or 'inkling_answer_reserve' not in extra:
            continue
        # A sampled row is eligible only after its single anchor has been
        # resampled. The host sampler cannot accept speculative successors.
        if not runner._request_is_speculable(rid) and int(counts[row]) != 1:
            continue
        budget = getattr(params, 'max_tokens', None)
        reserve = extra['inkling_answer_reserve']
        past = req.output_token_ids
        if type(reserve) is not int or type(budget) is not int or not 8 <= reserve <= budget - 4:
            continue
        if not len(past) <= budget - reserve - 1 < len(past) + int(counts[row]):
            continue
        j = replacement(past, committed[row, :int(counts[row])].tolist(), budget, reserve)
        if j is None:
            continue
        if result is committed:
            result = committed.clone()
            kept = counts.clone()
        # Any later proposals used the old token and must be discarded.
        result[row, j] = CLOSE
        kept[row] = j + 1
        print(f"[inkling] closed thinking block at {len(past)+j+1} of {budget} generated tokens", flush=True)
    return result, kept
