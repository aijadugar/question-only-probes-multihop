"""Answer normalization, containment guard, F1, imbalance warning, duplicates."""

from __future__ import annotations

from qprobe.data.labels import (
    MIN_CONTAINMENT_ALIAS_LEN,
    compute_correctness,
    contain_match,
    cross_split_duplicates,
    duplicate_questions,
    exact_match,
    label_distribution,
    label_from_prediction,
    normalize_answer,
    normalize_gold,
    token_f1,
    warn_if_imbalanced,
)
from qprobe.data.schema import Example


def test_normalize_is_idempotent_and_strips_articles():
    raw = "The  Café,  (Paris)!"
    once = normalize_answer(raw)
    assert once == normalize_answer(once)
    assert normalize_answer("the answer") == "answer"


def test_normalize_handles_none():
    assert normalize_answer(None) == ""


def test_exact_match_and_containment():
    gold = ["Sinclair Lewis"]
    assert exact_match("sinclair lewis", gold)
    assert not exact_match("Lewis Sinclair", gold)
    assert contain_match("Sinclair Lewis was the author", gold)


def test_short_gold_alias_requires_exact_match():
    """A <3-character alias must not match by substring."""
    assert MIN_CONTAINMENT_ALIAS_LEN == 3
    assert contain_match("no", ["no"])
    assert not contain_match("north dakota", ["no"])
    assert not contain_match("2021", ["1"])
    assert contain_match("1", ["1"])  # exact still counts
    assert contain_match("the year 1994 was", ["1994"])  # long alias, containment


def test_containment_is_whole_word_for_long_aliases():
    assert not contain_match("Crambidaexyz", ["Crambidae"])
    assert contain_match("a Crambidae moth", ["Crambidae"])


def test_token_f1_matches_squad_style():
    assert token_f1("paris", ["paris"]) == 1.0
    assert token_f1("paris france", ["paris"]) == 2 * (0.5 * 1.0) / 1.5
    assert token_f1("", ["paris"]) == 0.0
    assert token_f1("tokyo", ["paris"]) == 0.0


def test_compute_correctness_and_label():
    result = compute_correctness("Sinclair Lewis", ["Sinclair Lewis"])
    assert result["correct_contain"] is True
    assert result["exact_match"] is True
    assert result["f1"] == 1.0
    assert label_from_prediction("Sinclair Lewis", ["Sinclair Lewis"]) == 0
    assert label_from_prediction("someone else", ["Sinclair Lewis"]) == 1


def test_normalize_gold_dedupes_and_drops_empty():
    assert normalize_gold(["Paris", "paris", " the Paris ", ""]) == ["paris"]


def test_label_distribution_and_imbalance_warning(caplog):
    distribution = label_distribution([0, 0, 0, 1])
    assert distribution == {"n": 4, "n_wrong": 1, "n_correct": 3, "share_wrong": 0.25}
    assert warn_if_imbalanced([0] * 100 + [1], split_name="tiny") is True
    assert "CLASS IMBALANCE" in caplog.text
    assert warn_if_imbalanced([0] * 50 + [1] * 50, split_name="ok") is False


def test_duplicate_questions_detects_repeats():
    examples = [
        Example(id="a", dataset="d", question="What is X?"),
        Example(id="b", dataset="d", question="what is x"),
        Example(id="c", dataset="d", question="Other?"),
    ]
    dupes = duplicate_questions(examples)
    assert list(dupes) == ["what is x"]
    assert dupes["what is x"] == ["a", "b"]


def test_cross_split_duplicates_lists_test_ids():
    train = [Example(id="t1", dataset="d", question="Same question?")]
    test = [
        Example(id="e1", dataset="d", question="same question"),
        Example(id="e2", dataset="d", question="Different?"),
    ]
    clashes = cross_split_duplicates(train, test)
    assert clashes == {"same question": ["e1"]}
