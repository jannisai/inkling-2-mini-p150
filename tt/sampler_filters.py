"""INKLING_SAMPLER_UNBOUNDED=1: a top_k or top_p that truncates nothing does not reach vLLM's filter.

The plugin in the image passes every request's top_k and top_p to vLLM's sampler as tensors, also when they are the
defaults (top_p 1.0, top_k the vocabulary). vLLM's PyTorch filter then sorts the whole logits row for each sampled
token: on the card 5.8 to 6.4 ms of the 8.8 to 9.4 ms a sampled token spends outside the adapter (round 15,
`run.sh sampled`, the stack sampler). Newer plugins replace such a tensor by None, as vLLM's own GPU input batch
does. This wraps vLLM's `Sampler.sample` to do the same before the filter: a top_p of 1.0 for every row masks only
tokens whose probability is already 0 in float32, and a top_k of at least the row's width masks none, so the
sampled tokens are the same. A batch in which any request sets a real top_k or top_p keeps the filter as it is.
Original to this repository.
"""
import copy
import dataclasses
import os


def unbounded(k, p, width):
    """(k, p) with None for a filter that truncates no row of a logits row `width` wide."""
    if k is not None and bool((k >= width).all()):
        k = None
    if p is not None and bool((p >= 1.0).all()):
        p = None
    return k, p


def _without(metadata, k, p):
    try:
        return dataclasses.replace(metadata, top_k=k, top_p=p)
    except (TypeError, ValueError):
        out = copy.copy(metadata)
        out.top_k, out.top_p = k, p
        return out


def install(sampler_cls):
    """Wrap sampler_cls.sample (vLLM's Sampler: sample(self, logits, sampling_metadata, ...)); once."""
    original = sampler_cls.sample
    if getattr(original, "_inkling_unbounded", False):
        return False

    def sample(self, logits, sampling_metadata, *args, **kwargs):
        k, p = getattr(sampling_metadata, "top_k", None), getattr(sampling_metadata, "top_p", None)
        if k is not None or p is not None:
            k2, p2 = unbounded(k, p, logits.shape[-1])
            if k2 is not k or p2 is not p:
                sampling_metadata = _without(sampling_metadata, k2, p2)
        return original(self, logits, sampling_metadata, *args, **kwargs)

    sample._inkling_unbounded = True
    sample.__wrapped__ = original
    sampler_cls.sample = sample
    return True


def install_from_env():
    """Install on vLLM's Sampler when INKLING_SAMPLER_UNBOUNDED=1 and vLLM is importable; returns whether it did."""
    if os.getenv("INKLING_SAMPLER_UNBOUNDED", "0") != "1":
        return False
    try:
        from vllm.v1.sample.sampler import Sampler
    except ImportError:
        return False
    return install(Sampler)
