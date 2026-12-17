"""Greedy generation: batching, left padding, per-token stats, fp16 safety."""

from __future__ import annotations

import numpy as np
import pytest

from qprobe.generate import (
    GenerationStats,
    _cut_at_newline,
    _decode_answer,
    greedy_generate,
)
from qprobe.numerics import NonFiniteError, check_finite


class StubTokenizer:
    padding_side = "left"
    pad_token_id = 0
    eos_token_id = None

    def __init__(self):
        self.vocab = {1: "a", 2: "b", 3: "c"}

    def __call__(self, texts, return_tensors=None, padding=True, truncation=True, max_length=2048):
        if isinstance(texts, str):
            texts = [texts]
        ids = [[1, 2, 3] for _ in texts]
        return _Batch(ids)

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.vocab.get(int(i), "") for i in ids)


class _Batch:
    def __init__(self, ids):
        import torch

        self.input_ids = torch.tensor(ids, dtype=torch.long)
        self.attention_mask = torch.ones_like(self.input_ids)

    def to(self, device):
        return self


class StubModel:
    """Always predicts token 1, with a flat-ish distribution."""

    def __init__(self, nan: bool = False):
        self.nan = nan
        self.last_kwargs = {}

    def generate(self, input_ids, attention_mask=None, max_new_tokens=24, **kwargs):
        from types import SimpleNamespace

        import torch

        self.last_kwargs = kwargs
        batch = int(input_ids.shape[0])
        new = torch.full((batch, max_new_tokens), 1, dtype=torch.long)
        sequences = torch.cat([input_ids, new], dim=-1)
        step_logits = torch.zeros((batch, 8), dtype=torch.float32)
        step_logits[:, 1] = 5.0
        if self.nan:
            step_logits[:, 1] = float("nan")
        scores = tuple(step_logits.clone() for _ in range(max_new_tokens))
        return SimpleNamespace(sequences=sequences, scores=scores)


def test_greedy_generate_returns_stats_per_prompt():
    stats = greedy_generate(
        StubModel(), StubTokenizer(), ["p1", "p2"], max_new_tokens=3, batch_size=2, stop_at_newline=False
    )
    assert len(stats) == 2
    for item in stats:
        assert isinstance(item, GenerationStats)
        assert item.n_tokens == 3
        assert len(item.token_logprobs) == 3
        assert all(lp <= 0 for lp in item.token_logprobs)
        assert all(ent >= 0 for ent in item.token_entropies)


def test_per_token_logprobs_are_aligned_per_question():
    stats = greedy_generate(
        StubModel(), StubTokenizer(), ["a", "b", "c"], max_new_tokens=2, batch_size=3, stop_at_newline=False
    )
    # identical stub logits -> identical stats for every row (no row/column mix-up)
    assert stats[0].token_logprobs == pytest.approx(stats[1].token_logprobs)
    assert stats[0].mean_token_entropy == pytest.approx(stats[2].mean_token_entropy)


def test_right_padding_is_rejected():
    tokenizer = StubTokenizer()
    tokenizer.padding_side = "right"
    with pytest.raises(ValueError, match="padding_side"):
        greedy_generate(StubModel(), tokenizer, ["p"], max_new_tokens=1)


def test_non_finite_logits_raise():
    with pytest.raises(NonFiniteError):
        greedy_generate(StubModel(nan=True), StubTokenizer(), ["p"], max_new_tokens=1)


def test_empty_prompt_list():
    assert greedy_generate(StubModel(), StubTokenizer(), [], max_new_tokens=3) == []


def test_newline_cut_finds_the_token():
    tokenizer = StubTokenizer()
    tokenizer.vocab[9] = "\n"
    assert _cut_at_newline([1, 9, 2], tokenizer) == 1
    assert _cut_at_newline([1, 2], tokenizer) == 2


def test_decode_answer_stops_at_newline():
    tokenizer = StubTokenizer()
    tokenizer.vocab[9] = "\n"
    text, kept, truncated = _decode_answer([1, 2, 9, 3], tokenizer, stop_at_newline=True)
    assert text == "ab"
    assert kept == [1, 2]
    assert truncated is True
    text, kept, truncated = _decode_answer([1, 2], tokenizer, stop_at_newline=False)
    assert text == "ab" and truncated is False


def test_check_finite_reports_the_where():
    import torch

    with pytest.raises(NonFiniteError, match="unit-test tensor"):
        check_finite(torch.tensor([1.0, float("inf")]), where="unit-test tensor")
    assert check_finite(torch.tensor([1.0]), where="ok") is not None


def test_generation_stats_means_ignore_nothing():
    stats = GenerationStats(
        text="x", token_ids=[1, 2], token_logprobs=[-1.0, -3.0], token_entropies=[2.0]
    )
    assert stats.mean_logprob == pytest.approx(-2.0)
    # entropy list length is independent; its own mean is over its own length
    assert stats.mean_token_entropy == pytest.approx(2.0)
    assert stats.n_tokens == 2


def test_generation_stats_empty_is_nan():
    stats = GenerationStats(text="")
    assert np.isnan(stats.mean_logprob)
    assert np.isnan(stats.mean_token_entropy)


def test_sample_answers_groups_by_question_and_reports_measured_cost():
    from types import SimpleNamespace

    import torch

    from qprobe.sampling import sample_answers

    class SampleModel(StubModel):
        def generate(self, input_ids, attention_mask=None, max_new_tokens=24, **kwargs):
            new = torch.full((input_ids.shape[0], max_new_tokens), 2, dtype=torch.long)
            return SimpleNamespace(sequences=torch.cat([input_ids, new], dim=-1))

    tokenizer = StubTokenizer()
    tokenizer.eos_token_id = None
    stats: dict = {}
    samples = sample_answers(
        SampleModel(),
        tokenizer,
        ["p1", "p2"],
        n_samples=3,
        max_new_tokens=2,
        batch_size=2,
        device="cpu",
        seed=7,
        stats=stats,
    )
    assert len(samples) == 2
    assert all(len(group) == 3 for group in samples)
    assert samples[0][0] == "bb"  # token 2 -> "b"
    assert stats["forward_passes"] == 2 * 2 * 3  # steps x questions x samples
    assert stats["generated_tokens"] == 2 * 3 * 2


def test_sample_answers_rejects_zero_samples():
    from qprobe.sampling import sample_answers

    with pytest.raises(ValueError, match="n_samples"):
        sample_answers(StubModel(), StubTokenizer(), ["p"], n_samples=0, device="cpu")


def test_dtype_kwarg_matches_the_transformers_major_version():
    import torch

    from qprobe.models import dtype_kwarg_for

    assert dtype_kwarg_for(torch.float16, major=4) == {"torch_dtype": torch.float16}
    assert dtype_kwarg_for(torch.float16, major=5) == {"dtype": torch.float16}
