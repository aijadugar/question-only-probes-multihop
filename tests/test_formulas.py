"""Every paper formula: independent reference vs the library implementation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qprobe import formulas
from qprobe.entailment import self_consistency_from_labels
from qprobe.generate import GenerationStats
from qprobe.metrics import (
    apply_platt,
    aurac,
    auroc,
    brier_score,
    ece,
    selective_accuracy,
    transfer_gap,
)
from qprobe.probes import fit_probe
from qprobe.signals.entropy import (
    mean_logprob_error,
    mean_token_entropy_error,
    token_entropy_from_logits,
)
from qprobe.signals.ptrue import normalized_ptrue, ptrue_error
from qprobe.signals.semantic_entropy import discrete_semantic_entropy

# --------------------------------------------------------------------------- #
# Registry / emission
# --------------------------------------------------------------------------- #


def test_every_formula_has_latex_label_and_description():
    assert len(formulas.FORMULAS) >= 14
    for key, formula in formulas.FORMULAS.items():
        assert formula.latex.strip()
        assert formula.key == f"eq:{key}"
        assert formula.description.strip()
        assert callable(formula.reference)


def test_tex_has_one_equation_and_label_per_formula():
    text = formulas.render_tex()
    assert text.count(r"\begin{equation}") == len(formulas.FORMULAS)
    for formula in formulas.FORMULAS.values():
        assert rf"\label{{{formula.key}}}" in text


def test_markdown_has_double_dollar_blocks():
    text = formulas.render_markdown()
    assert text.count("$$") == 2 * len(formulas.FORMULAS)
    assert "do not edit by hand" in text.lower()


def test_write_formulas_creates_both_files(tmp_path):
    outputs = formulas.write_formulas(tmp_path / "assets", tmp_path / "docs")
    assert outputs["tex"].exists()
    assert outputs["markdown"].exists()
    assert outputs["tex"].read_text(encoding="utf-8").count(r"\label{eq:") == len(
        formulas.FORMULAS
    )


def test_wide_formulas_use_split_so_they_stay_inside_the_margin():
    """Each row of a wide equation is short enough not to overfull the text block."""
    wide = (
        "tokenentropy",
        "semanticentropy",
        "selfconsistency",
        "ptrue",
        "probe",
        "probeobjective",
        "auroc",
        "ece",
        "aurac",
        "transfergap",
    )
    for key in wide:
        assert r"\begin{split}" in formulas.FORMULAS[key].latex, key
    for key, formula in formulas.FORMULAS.items():
        for line in formula.latex.splitlines():
            assert len(line) <= 110, f"{key}: line too long ({len(line)} chars): {line}"


def test_label_to_macro_is_letters_only():
    for formula in formulas.FORMULAS.values():
        macro = formulas.label_to_macro(formula.key)
        assert macro.isalpha(), macro


# --------------------------------------------------------------------------- #
# mean log-probability
# --------------------------------------------------------------------------- #


def test_mean_logprob_formula_matches_code():
    logprobs = [-0.2, -0.5, -1.1]
    reference = formulas.ref_mean_logprob(logprobs)
    assert reference == pytest.approx(np.mean(logprobs))
    assert mean_logprob_error(reference) == pytest.approx(-reference)
    stats = GenerationStats(text="x", token_logprobs=logprobs)
    assert stats.mean_logprob == pytest.approx(reference)


def test_mean_logprob_empty_is_nan():
    assert math.isnan(formulas.ref_mean_logprob([]))
    assert math.isnan(mean_logprob_error(float("nan")))


# --------------------------------------------------------------------------- #
# mean token entropy
# --------------------------------------------------------------------------- #


def test_token_entropy_formula_matches_code():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 11))
    reference = formulas.ref_mean_token_entropy(logits)
    per_row = np.mean([token_entropy_from_logits(row) for row in logits])
    assert reference == pytest.approx(per_row, rel=1e-10)
    assert mean_token_entropy_error(reference) == pytest.approx(reference)


def test_token_entropy_of_a_one_hot_distribution_is_zero():
    logits = np.array([[0.0, 100.0, 0.0]])
    assert formulas.ref_mean_token_entropy(logits) == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# semantic entropy / self-consistency
# --------------------------------------------------------------------------- #


def test_semantic_entropy_formula_matches_code():
    labels = [0, 0, 0, 1, 2]
    reference = formulas.ref_semantic_entropy(labels)
    assert reference == pytest.approx(discrete_semantic_entropy(labels))
    expected = -(0.6 * math.log(0.6) + 2 * 0.2 * math.log(0.2))
    assert reference == pytest.approx(expected)


def test_semantic_entropy_is_zero_for_one_cluster():
    assert discrete_semantic_entropy([3, 3, 3], 3) == pytest.approx(0.0)


def test_self_consistency_formula_matches_code():
    labels = [7, 7, 7, 2, 7]  # greedy=7, three of four samples in its cluster
    reference = formulas.ref_self_consistency(labels)
    assert reference == pytest.approx(0.75)
    assert reference == pytest.approx(self_consistency_from_labels(labels, 4))


# --------------------------------------------------------------------------- #
# P(True)
# --------------------------------------------------------------------------- #


def test_ptrue_formula_matches_code():
    for pt, pf in [(1.0, -1.0), (0.0, 0.0), (3.2, 2.1), (-5.0, -2.0)]:
        reference = formulas.ref_ptrue(pt, pf)
        assert reference == pytest.approx(normalized_ptrue(pt, pf))
        assert ptrue_error(reference) == pytest.approx(1.0 - reference)


def test_ptrue_is_half_when_logits_tie():
    assert normalized_ptrue(0.0, 0.0) == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# probe probability and objective
# --------------------------------------------------------------------------- #


def test_probe_probability_formula_matches_predict_proba():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 4))
    y = (X[:, 0] + rng.normal(0.2, 0.4, 200) > 0).astype(int)
    probe = fit_probe(X[:150], y[:150], X[150:], y[150:], c_grid=[1.0])
    x = X[0]
    z = (x - probe.scaler.mean_) / probe.scaler.scale_
    reference = formulas.ref_probe_probability(probe.clf.coef_[0], z, probe.clf.intercept_[0])
    assert reference == pytest.approx(probe.predict_proba(x[None, :])[0], rel=1e-9)


def test_logistic_objective_at_zero_matches_closed_form():
    X = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    y = np.array([1, 0, 1])
    C = 2.0
    # w=0, b=0 -> log(1+exp(0)) = log 2 per example
    assert formulas.ref_logistic_objective(np.zeros(2), 0.0, X, y, C) == pytest.approx(
        C * len(y) * math.log(2)
    )


def test_fitting_reduces_the_objective():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] > 0).astype(int)
    probe = fit_probe(X[:150], y[:150], X[150:], y[150:], c_grid=[10.0])
    C = probe.C
    at_zero = formulas.ref_logistic_objective(np.zeros(3), 0.0, X[:150], y[:150], C)
    at_fit = formulas.ref_logistic_objective(
        probe.clf.coef_[0], probe.clf.intercept_[0], X[:150], y[:150], C
    )
    assert at_fit < at_zero


# --------------------------------------------------------------------------- #
# metrics formulas
# --------------------------------------------------------------------------- #


def test_auroc_formula_matches_code_with_ties():
    scores = np.array([0.2, 0.5, 0.5, 0.9, 0.1, 0.7])
    labels = np.array([0, 1, 0, 1, 0, 1])
    assert formulas.ref_auroc(scores, labels) == pytest.approx(auroc(scores, labels))


def test_ece_formula_matches_code():
    probs = np.array([0.05, 0.15, 0.85, 0.95, 0.35, 0.65])
    labels = np.array([0, 1, 1, 1, 0, 0])
    assert formulas.ref_ece(probs, labels) == pytest.approx(ece(probs, labels))


def test_brier_formula_matches_code():
    probs = np.array([0.1, 0.9, 0.4, 0.6])
    labels = np.array([0, 1, 1, 0])
    assert formulas.ref_brier(probs, labels) == pytest.approx(brier_score(probs, labels))


def test_platt_formula_matches_code():
    scores = np.array([-1.0, 0.0, 1.0, 2.0])
    assert np.allclose(formulas.ref_platt(scores, 1.5, -0.2), apply_platt(scores, 1.5, -0.2))


def test_aurac_formula_matches_code():
    rng = np.random.default_rng(12)
    scores = rng.random(60)
    labels = (scores + rng.normal(0, 0.4, 60) > 0.5).astype(int)
    assert formulas.ref_aurac(scores, labels) == pytest.approx(aurac(scores, labels))


def test_selective_accuracy_formula_matches_code():
    scores = np.array([0.9, 0.8, 0.1, 0.2, 0.5, 0.3])
    labels = np.array([1, 1, 0, 0, 1, 0])
    code = selective_accuracy(scores, labels, coverages=(0.5, 0.8))
    for coverage in (0.5, 0.8):
        assert formulas.ref_selective_accuracy(scores, labels, coverage) == pytest.approx(
            code[coverage]
        )


def test_transfer_gap_formula_matches_code():
    assert formulas.ref_transfer_gap(0.8, 0.65) == pytest.approx(transfer_gap(0.8, 0.65))
    assert transfer_gap(0.8, 0.65) == pytest.approx(0.15)
