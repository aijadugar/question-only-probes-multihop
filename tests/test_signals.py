"""Signal extractors: error orientation, no silent fallbacks, failure counting."""

from __future__ import annotations

import numpy as np
import pytest

from qprobe.entailment import (
    cluster_entropy,
    mutual_entailment_clusters,
    self_consistency_from_labels,
)
from qprobe.generate import GenerationStats
from qprobe.prompts import parse_verbalized_confidence
from qprobe.signals.consistency import (
    compute_self_consistency,
    exact_agreement,
    self_consistency_error,
)
from qprobe.signals.entropy import (
    from_generation,
    mean_logprob_error,
    mean_token_entropy_error,
)
from qprobe.signals.ptrue import normalized_ptrue, ptrue_error
from qprobe.signals.semantic_entropy import (
    compute_semantic_entropy,
    failure_count,
)
from qprobe.signals.verbalized import parse_confidence_text, verbalized_error


class FakeScorer:
    """Clusters answers by exact text -- deterministic, no model."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    def entailment_matrix(self, question, answers):
        self.calls += 1
        if self.fail:
            raise RuntimeError("NLI exploded")
        n = len(answers)
        matrix = np.eye(n)
        for i in range(n):
            for j in range(n):
                if answers[i] == answers[j]:
                    matrix[i, j] = 1.0
        return matrix

    def cluster(self, question, answers, threshold=0.5):
        matrix = self.entailment_matrix(question, answers)
        return mutual_entailment_clusters(len(answers), matrix, threshold=threshold)


# --------------------------------------------------------------------------- #
# token-level entropy signals
# --------------------------------------------------------------------------- #


def test_entropy_signals_are_oriented_as_errors():
    assert mean_logprob_error(-0.5) == pytest.approx(0.5)
    assert mean_token_entropy_error(1.2) == pytest.approx(1.2)
    assert np.isnan(mean_logprob_error(float("nan")))


def test_from_generation_vectorizes():
    stats = [
        GenerationStats(text="a", token_ids=[1, 2], token_logprobs=[-0.1, -0.3], token_entropies=[0.2, 0.4]),
        GenerationStats(text="b", token_ids=[], token_logprobs=[], token_entropies=[]),
    ]
    payload = from_generation(stats)
    assert payload["mean_logprob"][0] == pytest.approx(-0.2)
    assert payload["logprob_error"][0] == pytest.approx(0.2)
    assert payload["token_entropy_error"][0] == pytest.approx(0.3)
    assert np.isnan(payload["mean_logprob"][1])
    assert payload["n_answer_tokens"] == [2, 0]


# --------------------------------------------------------------------------- #
# semantic entropy
# --------------------------------------------------------------------------- #


def test_cluster_entropy_matches_definition():
    assert cluster_entropy([0, 0, 1], 3) == pytest.approx(-(2 / 3) * np.log(2 / 3) - (1 / 3) * np.log(1 / 3))
    assert cluster_entropy([0, 0, 0], 3) == pytest.approx(0.0)


def test_mutual_entailment_requires_both_directions():
    # a->b yes, b->a no: must NOT merge
    matrix = np.eye(2)
    matrix[0, 1] = 0.9
    matrix[1, 0] = 0.1
    assert mutual_entailment_clusters(2, matrix) == [0, 1]
    # both directions: merge
    matrix[1, 0] = 0.9
    assert mutual_entailment_clusters(2, matrix) == [0, 0]


def test_mutual_entailment_is_transitive():
    matrix = np.eye(3)
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        matrix[i, j] = matrix[j, i] = 0.9
    assert mutual_entailment_clusters(3, matrix) == [0, 0, 0]


def test_semantic_entropy_no_longer_falls_back_to_log_n(monkeypatch):
    records = compute_semantic_entropy(
        ["q1", "q2"], [["Paris", "Paris", "Lyon"], ["x", "y", "z"]], scorer=FakeScorer(fail=True)
    )
    assert [r["failed"] for r in records] == [True, True]
    assert all(np.isnan(r["semantic_entropy"]) for r in records)
    assert failure_count(records) == 2
    for record in records:
        assert "failure_reason" in record


def test_semantic_entropy_uses_the_scorer_when_it_works():
    scorer = FakeScorer()
    records = compute_semantic_entropy(
        ["q"], [["Paris", "Paris", "Lyon"]], scorer=scorer, n_samples=3
    )
    assert records[0]["failed"] is False
    expected = -(2 / 3) * np.log(2 / 3) - (1 / 3) * np.log(1 / 3)
    assert records[0]["semantic_entropy"] == pytest.approx(expected)


def test_semantic_entropy_with_too_few_samples_is_a_failure_not_zero():
    records = compute_semantic_entropy(["q"], [["only-one"]], scorer=FakeScorer())
    assert records[0]["failed"] is True
    assert np.isnan(records[0]["semantic_entropy"])


def test_semantic_entropy_requires_a_scorer():
    records = compute_semantic_entropy(["q"], [["a", "b"]], scorer=None)
    assert records[0]["failed"] is True


# --------------------------------------------------------------------------- #
# self-consistency
# --------------------------------------------------------------------------- #


def test_self_consistency_clusters_the_greedy_answer_with_the_samples():
    scorer = FakeScorer()
    records = compute_self_consistency(
        ["q"],
        [["Paris", "Paris", "Lyon"]],
        ["Paris"],
        n_samples=3,
        scorer=scorer,
    )
    assert records[0]["self_consistency"] == pytest.approx(2 / 3)
    assert records[0]["error"] == pytest.approx(1 / 3)
    assert records[0]["failed"] is False


def test_self_consistency_error_is_one_minus_consistency():
    assert self_consistency_error(0.75) == pytest.approx(0.25)
    assert np.isnan(self_consistency_error(float("nan")))


def test_self_consistency_failure_is_nan():
    records = compute_self_consistency(
        ["q"], [["a", "b"]], ["a"], n_samples=2, scorer=FakeScorer(fail=True)
    )
    assert records[0]["failed"] is True
    assert np.isnan(records[0]["self_consistency"])
    assert np.isnan(records[0]["error"])


def test_self_consistency_greedy_not_in_samples_still_counts_its_cluster():
    scorer = FakeScorer()
    labels = scorer.cluster("q", ["greedy", "a", "a", "greedy"])
    # greedy joins sample "greedy" -> 1 of 3 samples
    assert self_consistency_from_labels(labels, 3) == pytest.approx(1 / 3)


def test_exact_agreement_is_a_diagnostic_only():
    assert exact_agreement(["Paris", "paris", "Lyon"], "Paris") == pytest.approx(2 / 3)
    assert exact_agreement([], "Paris") != exact_agreement([], "Paris")  # NaN


# --------------------------------------------------------------------------- #
# verbalized confidence
# --------------------------------------------------------------------------- #


def test_verbalized_error_inverts_confidence():
    assert verbalized_error(100) == pytest.approx(0.0)
    assert verbalized_error(25) == pytest.approx(0.75)
    assert np.isnan(verbalized_error(float("nan")))


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Answer: Paris\nConfidence: 85", 85),
        ("confidence: 0", 0),
        ("Confidence: 100", 100),
        ("I am 40% sure", 40),
        ("Answer: x\n75", 75),
    ],
)
def test_parse_verbalized_confidence_accepts_valid_values(text, expected):
    value, parsed = parse_verbalized_confidence(text)
    assert parsed is True
    assert value == expected


@pytest.mark.parametrize("text", ["no number here", "Confidence: 400", ""])
def test_parse_verbalized_confidence_rejects_garbage(text):
    value, parsed = parse_verbalized_confidence(text)
    assert parsed is False
    assert value is None


def test_parse_confidence_text_records_failure_as_nan():
    record = parse_confidence_text("I refuse to answer")
    assert record["parsed"] is False
    assert np.isnan(record["error"])


# --------------------------------------------------------------------------- #
# P(True)
# --------------------------------------------------------------------------- #


def test_normalized_ptrue_is_a_ratio_not_a_raw_probability():
    # raw softmax of a two-token vocab would be the same; use logits whose
    # softmax over the full vocab is far smaller than the normalized ratio.
    ptrue = normalized_ptrue(2.0, 0.0)
    assert ptrue == pytest.approx(np.exp(2) / (np.exp(2) + 1))
    assert ptrue_error(ptrue) == pytest.approx(1 - ptrue)
    assert np.isnan(ptrue_error(float("nan")))


def test_choice_token_ids_rejects_identical_tokens():
    class Stub:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [7]}

    from qprobe.signals.ptrue import choice_token_ids

    with pytest.raises(ValueError, match="same token id"):
        choice_token_ids(Stub())
