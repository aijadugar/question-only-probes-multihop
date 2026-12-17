"""DeBERTa clustering: mutual entailment, batching, caching, no downloads."""

from __future__ import annotations

import pytest

from qprobe.entailment import (
    NLIScorer,
    cluster_entropy,
    get_scorer,
    reset_model_cache,
    self_consistency_from_labels,
)


class StubTokenizer:
    """Encodes 'premise' and 'hypothesis' as one pseudo-token each."""

    def __init__(self) -> None:
        self.calls: list[int] = []

    def __call__(self, premises, hypotheses, **kwargs):
        self.calls.append(len(premises))
        ids = []
        for premise, hypothesis in zip(premises, hypotheses, strict=True):
            ids.append([_token_id(premise), _token_id(hypothesis)])
        return {"input_ids": ids}


def _token_id(text: str) -> int:
    return hash(text) % 4096


class StubModel:
    """Entailment logits are high when the two pseudo-tokens are equal."""

    class _Config:
        id2label = {0: "contradiction", 1: "neutral", 2: "entailment"}

    def __init__(self) -> None:
        self.config = self._Config()
        self.calls = 0

    def __call__(self, input_ids, **kwargs):
        import torch

        self.calls += 1
        rows = []
        for pair in input_ids:
            first, second = int(pair[0]), int(pair[1])
            logits = [-5.0, -5.0, -5.0]
            logits[2 if first == second else 0] = 5.0
            rows.append(logits)
        logits = torch.tensor(rows, dtype=torch.float32)

        class _Output:
            pass

        output = _Output()
        output.logits = logits
        return output


@pytest.fixture
def scorer() -> NLIScorer:
    stub = NLIScorer(model_name="stub", device="cpu", batch_size=2)
    stub.model = StubModel()
    stub.tokenizer = StubTokenizer()
    stub.entailment_index = 2
    return stub


def test_entailment_index_comes_from_the_model_config():
    from qprobe.entailment import _entailment_index

    class Config:
        id2label = {0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}

    class Model:
        config = Config()

    assert _entailment_index(Model()) == 2


def test_identical_answers_merge_different_answers_do_not(scorer):
    labels = scorer.cluster("question", ["Paris", "Paris", "Lyon"])
    assert labels[0] == labels[1]
    assert labels[0] != labels[2]


def test_mutual_entailment_matrix_is_directional(scorer):
    matrix = scorer.entailment_matrix("q", ["A", "B"])
    # the stub is symmetric, but the API must return a full n x n matrix
    assert matrix.shape == (2, 2)
    assert matrix[0, 0] == 1.0 and matrix[1, 1] == 1.0
    assert matrix[0, 1] == pytest.approx(matrix[1, 0])


def test_pair_judgments_are_cached(scorer):
    calls_before = scorer.model.calls
    scorer.entailment_matrix("q", ["A", "A", "B"])
    first_calls = scorer.model.calls - calls_before
    cache_size = len(scorer.cache)
    scorer.entailment_matrix("q", ["A", "A", "B"])
    assert scorer.model.calls - calls_before == first_calls, "second pass must hit the cache"
    assert len(scorer.cache) == cache_size


def test_pairs_are_batched(scorer):
    scorer.batch_size = 2
    scorer.entailment_matrix("q", ["A", "B", "C"])
    # 3*2 = 6 ordered pairs, batches of 2 -> 3 model calls
    assert scorer.model.calls == 3
    assert scorer.tokenizer.calls == [2, 2, 2]


def test_cluster_entropy_and_self_consistency_helpers():
    assert cluster_entropy([0, 0, 1], 3) == pytest.approx(0.6365141682948128)
    assert self_consistency_from_labels([0, 0, 0, 1], 3) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        self_consistency_from_labels([0, 0], 3)


def test_get_scorer_caches_per_model_and_device():
    reset_model_cache()
    first = get_scorer("stub", device="cpu")
    second = get_scorer("stub", device="cpu")
    assert first is second
    reset_model_cache()
    assert get_scorer("stub", device="cpu") is not first


def test_failure_raises_instead_of_returning_a_fake_entropy():
    broken = NLIScorer(model_name="stub", device="cpu")
    broken.model = StubModel()
    broken.tokenizer = StubTokenizer()
    broken.entailment_index = 2

    def explode(*args, **kwargs):
        raise RuntimeError("nli down")

    broken._score_pairs = explode  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="nli down"):
        broken.cluster("q", ["A", "B"])
