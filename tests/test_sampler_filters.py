"""Host test of tt/sampler_filters.py (INKLING_SAMPLER_UNBOUNDED): which filters are dropped, that the metadata
the wrapped sampler sees changes only then, and that dropping an all-ones top_p and a full-width top_k gives the
same token as vLLM's sort filter (its PyTorch form, restated here from vLLM 0.26 as a reference) with the plugin's
exponential-noise sampling.

Run: python3 -m pytest -q tests/test_sampler_filters.py"""
import dataclasses
import importlib.util
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("sampler_filters", os.path.join(HERE, "..", "tt", "sampler_filters.py"))
filters = importlib.util.module_from_spec(spec)
spec.loader.exec_module(filters)


@dataclasses.dataclass
class Metadata:                  # the fields of vLLM's SamplingMetadata that matter here
    temperature: torch.Tensor
    top_p: torch.Tensor | None
    top_k: torch.Tensor | None
    generators: dict


def sort_filter(logits, k, p):
    """vLLM 0.26 apply_top_k_top_p_pytorch, as used on this platform (the sort, then top-k and top-p masks)."""
    if k is None and p is None:
        return logits
    logits_sort, logits_idx = logits.sort(dim=-1, descending=False)
    if k is not None:
        top_k_mask = logits_sort.size(1) - k.to(torch.long)
        top_k_mask = logits_sort.gather(1, top_k_mask.unsqueeze(dim=1))
        logits_sort.masked_fill_(logits_sort < top_k_mask, -float("inf"))
    if p is not None:
        probs_sort = logits_sort.softmax(dim=-1, dtype=torch.float32)
        probs_sum = torch.cumsum(probs_sort, dim=-1, out=probs_sort)
        top_p_mask = probs_sum <= 1 - p.unsqueeze(dim=1)
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, -float("inf"))
    return logits.scatter_(dim=-1, index=logits_idx, src=logits_sort)


def draw(logits, k, p, noise):
    probs = sort_filter(logits.clone(), k, p).softmax(dim=-1, dtype=torch.float32)
    return probs.div(noise).argmax(dim=-1)


class FakeSampler:
    seen = []

    def sample(self, logits, sampling_metadata, logprobs_mode_override=None):
        FakeSampler.seen.append(sampling_metadata)
        return draw(logits, sampling_metadata.top_k, sampling_metadata.top_p, sampling_metadata.generators["noise"])


def test_unbounded():
    width = 10
    assert filters.unbounded(torch.tensor([10, 12]), torch.tensor([1.0, 1.0]), width) == (None, None)
    k, p = filters.unbounded(torch.tensor([10, 5]), torch.tensor([1.0, 0.9]), width)
    assert k is not None and p is not None                     # a real filter on one row keeps the tensor
    k, p = filters.unbounded(torch.tensor([10]), torch.tensor([0.95]), width)
    assert k is None and p is not None
    assert filters.unbounded(None, None, width) == (None, None)


def test_wrapped_sample_same_tokens_and_metadata():
    assert filters.install(FakeSampler) is True
    assert filters.install(FakeSampler) is False                # once
    torch.manual_seed(0)
    width = 200_058
    sampler = FakeSampler()
    for trial in range(20):
        # logits like a model's: a few large, a long tail, some far below (probability 0 in float32)
        logits = torch.randn(1, width) * 3
        logits[0, torch.randint(0, width, (2000,))] -= 200.0
        noise = torch.empty(1, width).exponential_()
        k, p = torch.tensor([width]), torch.tensor([1.0])
        reference = draw(logits, k, p, noise)                    # what the plugin gives now: the sort filter
        meta = Metadata(torch.tensor([0.8]), p, k, {"noise": noise})
        token = sampler.sample(logits.clone(), meta)
        assert torch.equal(token, reference), trial
        assert FakeSampler.seen[-1].top_k is None and FakeSampler.seen[-1].top_p is None
        assert meta.top_k is k and meta.top_p is p               # the caller's metadata is not changed
    # a real top_p reaches the filter unchanged; the full-width top_k beside it is dropped (it masks nothing)
    p = torch.tensor([0.9])
    meta = Metadata(torch.tensor([0.8]), p, torch.tensor([width]), {"noise": noise})
    token = sampler.sample(logits.clone(), meta)
    assert FakeSampler.seen[-1].top_p is p and FakeSampler.seen[-1].top_k is None
    assert torch.equal(token, draw(logits, torch.tensor([width]), p, noise))
    # a real top_k on its own reaches the filter unchanged
    meta = Metadata(torch.tensor([0.8]), torch.tensor([1.0]), torch.tensor([50]), {"noise": noise})
    sampler.sample(logits.clone(), meta)
    assert FakeSampler.seen[-1].top_k is meta.top_k and FakeSampler.seen[-1].top_p is None


def test_off_without_the_switch():
    old = os.environ.pop("INKLING_SAMPLER_UNBOUNDED", None)
    try:
        assert filters.install_from_env() is False
    finally:
        if old is not None:
            os.environ["INKLING_SAMPLER_UNBOUNDED"] = old
