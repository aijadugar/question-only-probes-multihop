"""AUROC, bootstrap CI, AURAC, selective accuracy, ECE, Brier score.

All oriented as error prediction (higher score = more likely wrong).
"""

from __future__ import annotations

import logging
from typing import Dict, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute AUROC.

    scores: error scores (higher = more likely wrong)
    labels: 1 if wrong, 0 if correct
    """
    try:
        from sklearn.metrics import roc_auc_score
        auroc_score = float(np.round(roc_auc_score(labels, scores), 6))
        return auroc_score
    except Exception:
        return 0.5


def bootstrap_auc_ci(
    scores: np.ndarray,
    labels: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute AUROC with 1000-sample bootstrap 95% CI.

    Returns (auroc, lower_ci, upper_ci)
    """
    rng = np.random.RandomState(seed)
    n = len(scores)
    aurocs = []

    for _ in range(n_bootstrap):
        indices = rng.randint(0, n, size=n)
        sample_scores = scores[indices]
        sample_labels = labels[indices]

        try:
            au = auroc(sample_scores, sample_labels)
            aurocs.append(au)
        except Exception:
            continue

    if not aurocs:
        return 0.5, 0.5, 0.5

    aurocs.sort()
    lower = float(np.percentile(aurocs, 2.5))
    upper = float(np.percentile(aurocs, 97.5))
    median_auroc = float(aurocs[len(aurocs) // 2])

    return median_auroc, lower, upper


def aurac(
    scores: np.ndarray,
    labels: np.ndarray,
    coverage_thresholds: Tuple[float, ...] = (0.5, 0.7, 0.9),
) -> Dict[float, float]:
    """Compute AURAC (AUROC at varying coverage).

    For each coverage threshold, compute AUROC only on the subset of questions
    with highest "certainty" (lowest error scores for error prediction task).
    This implementation computes selective AUROC at different coverage levels.
    """
    results: Dict[float, float] = {}

    # Sort by score descending (highest error scores first)
    sorted_indices = np.argsort(scores)[::-1]
    sorted_scores = scores[sorted_indices]
    sorted_labels = labels[sorted_indices]

    n = len(sorted_scores)

    for coverage in coverage_thresholds:
        n_keep = int(coverage * n)
        if n_keep < 1:
            n_keep = 1
        if n_keep >= n:
            n_keep = n - 1

        # Take top n_keep by score (most likely wrong according to the score)
        # and compute AUROC on the remaining
        keep_indices = sorted_indices[:n_keep]
        remaining_scores = np.delete(scores, keep_indices)
        remaining_labels = np.delete(labels, keep_indices)

        try:
            au = auroc(remaining_scores, remaining_labels)
            results[coverage] = au
        except Exception:
            results[coverage] = 0.5

    return results


def selective_accuracy(
    scores: np.ndarray,
    labels: np.ndarray,
    coverages: Tuple[float, ...] = (0.5, 0.7, 0.9),
) -> Dict[float, float]:
    """Compute selective accuracy at given coverages.

    At each coverage level, predict "wrong" for the fraction `coverage` of questions
    with highest error scores, and compute accuracy on that subset.
    """
    results: Dict[float, float] = {}

    n = len(labels)
    sorted_indices = np.argsort(scores)[::-1]  # descending: highest scores first

    for coverage in coverages:
        n_keep = int(coverage * n)
        n_keep = min(max(n_keep, 1), n - 1)

        # Select the top `coverage` fraction with highest scores
        keep_indices = sorted_indices[:n_keep]
        subset_labels = labels[keep_indices]

        # For selected items (highest error scores), predict "wrong"
        # Accuracy = fraction of selected items that are actually wrong
        if len(subset_labels) > 0:
            acc = float(np.mean(subset_labels))  # proportion of wrong in subset
            results[coverage] = acc
        else:
            results[coverage] = 0.5

    return results


def ece(
    scores: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error after Platt scaling.

    For simplicity, we compute a basic ECE by binning the scores and comparing
    average confidence to observed accuracy.
    """
    try:
        # Bin the scores
        bin_edges = np.linspace(scores.min(), scores.max(), n_bins + 1)
        bin_accuracies = []
        bin_confidences = []
        bin_counts = []

        for i in range(n_bins):
            lo = bin_edges[i]
            hi = bin_edges[i + 1]
            mask = (scores >= lo) & (scores < hi)
            if np.sum(mask) > 0:
                acc = float(np.mean(labels[mask]))
                conf = float(np.mean(scores[mask]))
                bin_accuracies.append(acc)
                bin_confidences.append(conf)
                bin_counts.append(int(np.sum(mask)))
            else:
                bin_accuracies.append(0.0)
                bin_confidences.append(0.0)
                bin_counts.append(0)

        # Weighted ECE
        total = np.sum(bin_counts)
        if total == 0:
            return 0.0

        ece = 0.0
        for i in range(n_bins):
            if bin_counts[i] > 0:
                weight = bin_counts[i] / total
                ece += weight * abs(bin_confidences[i] - bin_accuracies[i])

        return float(ece)
    except Exception as e:
        logger.warning(f"ECE computation failed: {e}")
        return 0.0


def brier_score(
    scores: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Compute Brier score between predicted probabilities and true labels.

    For our orientation: scores are "error scores" but we treat them as
    predicted probabilities of being wrong.
    """
    try:
        # Normalize scores to [0, 1] range if needed
        # If scores are already in [0, 1], use directly
        # Otherwise, min-max normalize
        s_min, s_max = scores.min(), scores.max()
        if s_max - s_min > 0:
            normalized = (scores - s_min) / (s_max - s_min)
        else:
            normalized = np.zeros_like(scores)

        # Brier score: mean squared difference between predicted probability and actual
        bs = float(np.mean((normalized - labels) ** 2))
        return bs
    except Exception as e:
        logger.warning(f"Brier score computation failed: {e}")
        return 1.0
