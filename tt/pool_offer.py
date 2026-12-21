# SPDX-License-Identifier: MIT
"""Estimate the best DSpark offer count for a lone request on the P150.

A suffix hit bypasses both policies. The original margin table charges the
incremental cost of extra proposals. The score-based policy estimates the
accepted prefix length and uses the cost of the complete step.
"""
from bisect import bisect_right
from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite

# Empirical conditional acceptance frequencies by draft margin.
# Rows 2 and 3 are conditional on all earlier proposals being accepted.
CUTS = (.25, .5, .75, 1., 1.5, 2., 3., 4., 5., 7., 10.)
PROBABILITY = (
    (.222, .281, .315, .324, .347, .410, .536, .637, .727, .784, .941, .974),
    (.167, .167, .334, .361, .397, .397, .469, .613, .668, .845, .915, .983),
    (.181, .181, .230, .284, .342, .342, .477, .560, .686, .901, .904, .966),
)
VERIFY_MS = (17.97165, 20.65105, 23.35615)
TOKENS_PER_MS = .105


def calibrated_count(margins):
    """Pick among the available one-, two- and three-proposal programs."""
    if not 1 <= len(margins) <= len(PROBABILITY):
        raise ValueError("Expected one to three DSpark margins")
    best, best_score = 1, 0.
    probability, extras = 1., 0.
    for index, margin in enumerate(margins):
        if not isfinite(margin) or margin < 0:
            return 1
        probability *= PROBABILITY[index][bisect_right(CUTS, margin)]
        if index:
            extras += probability
            score = extras - TOKENS_PER_MS * (VERIFY_MS[index] - VERIFY_MS[0])
            if score > best_score:
                best, best_score = index + 1, score
    return best


# The chance of accepting proposal j, conditional on accepting all preceding
# proposals. Coefficients multiply (1, top-runner, top-16) after softcapping.
# These measured coefficients affect only the proposal count.
PEAK = (
    (-1.551861, .531655, .118720),
    (-1.382946, .604487, .061365),
    (-1.403457, .611560, .037678),
)
# Include the fixed commit and proposal cost when optimizing tokens per second.
BLOCK_MS = tuple(ms + 2.14 for ms in VERIFY_MS)


def peak_count(scores):
    return peak_prefix(scores)[0]


# A width-two verification built here has just one real input. Reuse
# its route for the discarded padding row so no other experts are read.
# The padding still has separate activations, KV writes and rollback.
_PAD_ROUTE = ContextVar("inkling_padding_route", default=False)


@contextmanager
def anchor_only():
    token = _PAD_ROUTE.set(True)
    try:
        yield
    finally:
        _PAD_ROUTE.reset(token)


def expert_routes(routes):
    if not _PAD_ROUTE.get():
        return routes
    if len(routes) != 2:
        raise ValueError("Expert route reuse needs one anchor and one padding row")
    return [routes[0], routes[0]]


def short_draft_limit(pitch, k_chunk, prefix_pitches):
    """Keep the live prefix and the 32-row proposal tile in different attention chunks."""
    if not pitch or not prefix_pitches:
        return 0
    if not 128 <= pitch <= 1024 or pitch % 32 or k_chunk < 32 or k_chunk % 32 or pitch % k_chunk:
        raise ValueError("INKLING_DRAFT_SHORT_PITCH needs 128..1024 rows aligned to key chunks and tiles")
    # With a partial last chunk the attention reduction groups the
    # confirmed keys together with the speculative ones. Match the old
    # reduction order by keeping that entire chunk exclusive to proposals.
    return pitch - k_chunk if pitch < min(prefix_pitches) else 0


def draft_mode(pos, prefix_limit, short_limit, copy_only):
    if copy_only:
        return "append"
    if short_limit and pos <= short_limit:
        return "short"
    return "prefix" if pos <= prefix_limit else "full"


def hit_threshold(value):
    p = float(value)
    if not 0 <= p <= 1:
        raise ValueError("INKLING_POOL_MIN_HIT must be a probability")
    return p


def peak_prefix(scores, *, min_hit=0.):
    """Choose 0..3 guesses by expected verified output per millisecond.

    One anchor is always confirmed. A later proposal counts only when the
    verifier has accepted the entire preceding prefix. All scores and timings
    are host scalars. This policy cannot change the target's choice.
    """
    from math import exp

    if not 1 <= len(scores) <= len(PEAK):
        raise ValueError("Expected one to three DSpark score pairs")
    best, rate = 1, 0.
    survival, tokens = 1., 1.
    for index, (top, runner) in enumerate(scores):
        if not isfinite(top) or not isfinite(runner) or top < runner:
            return 1, 0.
        bias, gap, height = PEAK[index]
        score = bias + gap * min(top - runner, 10.) + height * (min(30., max(0., top)) - 16.)
        survival /= 1. + exp(-score)
        if index == 0:
            first = survival
        tokens += survival
        if tokens > rate * BLOCK_MS[index]:
            best = index + 1
            rate = tokens / BLOCK_MS[index]
    return (0 if best == 1 and first < min_hit else best), survival


# P150a, 16 even development prompts. The last four corrections share a
# conditional fit. Reuse the three earlier coefficients unchanged.
LATE_PEAK = (-1.752982, .581314, -.011375)


def try_extension(count, survival, limit):
    """Check that all seven guesses fit and the first three are promising."""
    return count == 3 and limit >= 7 and .35 <= survival <= 1.


def keep_extension(survival, later):
    """Pay for four more target rows only if the expected gain exceeds their cost.

    Scores come from the same softcapped recurrent draft. Count each extra
    token only if all preceding positions would be accepted. At 80 tok/s
    the 7 ms between four and eight target rows costs 0.56 tokens.
    """
    from math import exp

    if len(later) != 4 or not 0. <= survival <= 1.:
        return False
    bias, gap, height = LATE_PEAK
    benefit = 0.
    for top, runner in later:
        if not isfinite(top) or not isfinite(runner) or top < runner:
            return False
        score = bias + gap * min(top - runner, 10.) + height * (min(30., max(0., top)) - 16.)
        survival /= 1. + exp(-score)
        benefit += survival
    return benefit > .56
