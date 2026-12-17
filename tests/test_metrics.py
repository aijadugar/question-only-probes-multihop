"""Metrics: tie-aware AUROC, bootstrap, ECE, Brier, Platt, AURAC, selective accuracy."""

from __future__ import annotations

import numpy as np
import pytest

from qprobe.metrics import (
    apply_platt,
    aurac,
    auroc,
    auroc_with_ci,
    bootstrap_auc_ci,
    brier_score,
    compute_metrics,
    drop_nonfinite,
    ece,
    platt_scaling,
    reliability_data,
    selective_accuracy,
    selective_risk,
)


def test_auroc_perfect_and_inverted():
    labels = np.array([0, 0, 1, 1])
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), labels) == 1.0
    assert auroc(np.array([0.9, 0.8, 0.2, 0.1]), labels) == 0.0


def test_auroc_ties_score_exactly_half():
    labels = np.array([0, 1])
    assert auroc(np.array([0.5, 0.5]), labels) == 0.5
    labels = np.array([0, 0, 1, 1])
    assert auroc(np.array([0.5, 0.5, 0.5, 0.5]), labels) == 0.5


def test_auroc_matches_brute_force_pairwise():
    rng = np.random.default_rng(0)
    for _ in range(20):
        scores = rng.integers(0, 4, size=40).astype(float)  # forces ties
        labels = rng.integers(0, 2, size=40)
        if np.unique(labels).size < 2:
            continue
        pos, neg = scores[labels == 1], scores[labels == 0]
        expected = (
            np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])
        ) / (pos.size * neg.size)
        assert auroc(scores, labels) == pytest.approx(expected)


def test_auroc_requires_both_classes():
    with pytest.raises(ValueError, match="single class"):
        auroc(np.array([0.1, 0.2]), np.array([1, 1]))


def test_metrics_reject_shape_mismatch():
    with pytest.raises(ValueError, match="same shape"):
        auroc(np.array([0.1, 0.2]), np.array([1]))


def test_bootstrap_is_seeded_and_brackets_the_estimate():
    rng = np.random.default_rng(5)
    scores = rng.random(200)
    labels = (scores + rng.normal(0, 0.3, 200) > 0.5).astype(int)
    low_a, high_a = bootstrap_auc_ci(scores, labels, n_bootstrap=200, seed=1)
    low_b, high_b = bootstrap_auc_ci(scores, labels, n_bootstrap=200, seed=1)
    assert (low_a, high_a) == (low_b, high_b)
    point = auroc(scores, labels)
    assert low_a <= point <= high_a


def test_bootstrap_counts_invalid_resamples():
    labels = np.array([0] * 19 + [1])
    scores = np.linspace(0, 1, 20)
    _, _, valid = bootstrap_auc_ci(scores, labels, n_bootstrap=300, seed=2, return_valid_count=True)
    assert 0 < valid <= 300


def test_auroc_with_ci_reports_chance_overlap():
    scores = np.array([0.5, 0.5, 0.5, 0.5, 0.6, 0.4])
    labels = np.array([0, 1, 0, 1, 0, 1])
    payload = auroc_with_ci(scores, labels, n_bootstrap=100, seed=3)
    assert payload["ci_includes_chance"] is True
    assert payload["n"] == 6


def test_ece_formula_on_a_hand_computed_example():
    probs = np.array([0.0, 0.0, 1.0, 1.0])
    labels = np.array([0, 1, 0, 1])
    # bin [0,0.1): conf 0, acc 0.5 -> 0.5 ; bin [0.9,1.0]: conf 1, acc 0.5 -> 0.5
    assert ece(probs, labels, n_bins=10) == pytest.approx(0.5)


def test_ece_is_zero_for_perfect_calibration():
    probs = np.array([0.2, 0.2, 0.8, 0.8])
    labels = np.array([0, 1, 0, 1])  # acc in each bin == 0.5? no: bin means differ
    # use exactly-calibrated synthetic data instead
    probs = np.array([0.0, 0.0, 1.0, 1.0])
    labels = np.array([0, 0, 1, 1])
    assert ece(probs, labels, n_bins=10) == pytest.approx(0.0)


def test_ece_rejects_out_of_range_probabilities():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ece(np.array([1.4, 0.2]), np.array([0, 1]))


def test_brier_formula():
    probs = np.array([0.0, 1.0, 0.5, 0.5])
    labels = np.array([0, 1, 0, 1])
    assert brier_score(probs, labels) == pytest.approx(0.125)


def test_platt_recovers_a_linear_shift():
    rng = np.random.default_rng(9)
    scores = rng.normal(size=4000)
    truth_a, truth_b = 2.0, -0.7
    probs = apply_platt(scores, truth_a, truth_b)
    labels = (rng.random(4000) < probs).astype(int)
    a, b = platt_scaling(scores, labels)
    assert a == pytest.approx(truth_a, abs=0.4)
    assert b == pytest.approx(truth_b, abs=0.4)


def test_platt_improves_brier_on_miscalibrated_scores():
    rng = np.random.default_rng(4)
    scores = rng.random(3000)
    labels = (rng.random(3000) < scores**3).astype(int)
    a, b = platt_scaling(scores, labels)
    calibrated = apply_platt(scores, a, b)
    assert brier_score(calibrated, labels) < brier_score(scores, labels)


def test_apply_platt_stays_in_unit_interval():
    out = apply_platt(np.array([-100.0, 0.0, 100.0]), 3.0, 1.0)
    assert np.all((out >= 0) & (out <= 1))


def test_selective_accuracy_keeps_lowest_error_scores():
    scores = np.array([0.9, 0.8, 0.1, 0.2])
    labels = np.array([1, 1, 0, 0])
    accuracy = selective_accuracy(scores, labels, coverages=(0.5,))
    assert accuracy[0.5] == pytest.approx(1.0)  # keeps the two correct ones
    risk = selective_risk(scores, labels, coverages=(1.0,))
    assert risk[1.0] == pytest.approx(0.5)


def test_selective_accuracy_is_one_minus_risk():
    scores = np.array([0.3, 0.9, 0.2, 0.6, 0.1])
    labels = np.array([0, 1, 0, 1, 0])
    accuracy = selective_accuracy(scores, labels, coverages=(0.4, 0.8))
    risk = selective_risk(scores, labels, coverages=(0.4, 0.8))
    for coverage in accuracy:
        assert accuracy[coverage] == pytest.approx(1.0 - risk[coverage])


def test_aurac_is_lower_for_a_better_ranking():
    labels = np.array([0, 0, 1, 1])
    good = np.array([0.1, 0.2, 0.8, 0.9])
    bad = np.array([0.9, 0.8, 0.2, 0.1])
    assert aurac(good, labels) < aurac(bad, labels)
    assert 0.0 <= aurac(good, labels) <= 1.0


def test_nonfinite_scores_are_excluded_and_counted():
    scores = np.array([0.1, np.nan, 0.9, 0.8, np.inf])
    labels = np.array([0, 1, 1, 1, 0])
    kept_scores, kept_labels, excluded = drop_nonfinite(scores, labels)
    assert excluded == 2
    assert kept_scores.size == 3


def test_compute_metrics_reports_exclusions():
    scores = np.array([0.1, np.nan, 0.9, 0.8, 0.2, 0.7])
    labels = np.array([0, 1, 1, 1, 0, 0])
    payload = compute_metrics(scores, labels, n_bootstrap=50)
    assert payload["n_excluded_nonfinite"] == 1
    assert payload["n"] == 5
    assert 0.0 <= payload["auroc"] <= 1.0


def test_compute_metrics_includes_calibration_when_probs_given():
    scores = np.array([0.1, 0.4, 0.9, 0.6, 0.2, 0.6, 0.3, 0.8])
    labels = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    probs = apply_platt(scores, 2.0, -1.0)
    payload = compute_metrics(scores, labels, probs=probs, n_bootstrap=50)
    assert "ece" in payload and "brier" in payload
    assert payload["ece"] >= 0.0


def test_reliability_data_bins_sum_to_n():
    rng = np.random.default_rng(2)
    probs = rng.random(100)
    labels = (rng.random(100) < probs).astype(int)
    data = reliability_data(probs, labels, n_bins=10)
    assert sum(data["count"]) == 100
    assert len(data["bin_centre"]) == 10
