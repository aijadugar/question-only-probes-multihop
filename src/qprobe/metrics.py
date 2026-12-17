"""Detection metrics, all oriented as *error* scores.

Orientation contract (enforced in ``signals/`` and relied on everywhere here):

* ``scores`` is an ERROR score -- higher means "more likely wrong";
* ``labels`` is 1 for a wrong answer, 0 for a correct one.

So AUROC here is ``P(score_wrong > score_right) + 0.5 * P(tie)``; "confidence"
in a calibration sense is the probability of being wrong, i.e. the score after
Platt scaling. Selective accuracy keeps the questions with the LOWEST error
score (the ones we believe are right).

Every function raises on degenerate input instead of silently returning 0.5,
and every function excludes non-finite scores explicitly, reporting how many
it dropped.
"""

from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_COVERAGES: Tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)


# --------------------------------------------------------------------------- #
# Input hygiene
# --------------------------------------------------------------------------- #


def _as_arrays(scores: Iterable[float], labels: Iterable[float]) -> Tuple[np.ndarray, np.ndarray]:
    s = np.asarray(list(scores) if not isinstance(scores, np.ndarray) else scores, dtype=float)
    y = np.asarray(list(labels) if not isinstance(labels, np.ndarray) else labels, dtype=float)
    if s.shape != y.shape:
        raise ValueError(f"scores and labels must have the same shape; got {s.shape} vs {y.shape}")
    return s, y


def drop_nonfinite(
    scores: Iterable[float], labels: Iterable[float]
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Drop questions whose score or label is non-finite.

    Returns ``(scores, labels, n_excluded)``. Failed signal computations must
    be stored as NaN and excluded here -- never silently imputed.
    """
    s, y = _as_arrays(scores, labels)
    finite = np.isfinite(s) & np.isfinite(y)
    excluded = int((~finite).sum())
    if excluded:
        logger.warning("Excluding %d question(s) with non-finite score/label", excluded)
    return s[finite], y[finite], excluded


def _require_two_classes(labels: np.ndarray, what: str = "AUROC") -> None:
    unique = np.unique(labels)
    if unique.size < 2:
        raise ValueError(
            f"{what} is undefined with a single class present (labels={unique.tolist()}, "
            f"n={labels.size}). Return an explicit error rather than a fake 0.5."
        )


# --------------------------------------------------------------------------- #
# AUROC (tie-aware, no sklearn needed)
# --------------------------------------------------------------------------- #


def _midranks(values: np.ndarray) -> np.ndarray:
    """Ranks with ties receiving the average of the covered ranks (1-based)."""
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(values.size, dtype=float)
    i = 0
    n = values.size
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)  # mean of ranks i+1 .. j
        i = j
    return ranks


def auroc(scores: Iterable[float], labels: Iterable[float]) -> float:
    """AUROC of an error score: ``P(score_wrong > score_right) + 0.5 P(tie)``.

    Computed with the Mann-Whitney U identity, so ties contribute exactly 0.5.
    """
    s, y = _as_arrays(scores, labels)
    _require_two_classes(y, "AUROC")
    ranks = _midranks(s)
    n_pos = float(np.sum(y == 1))
    n_neg = float(np.sum(y == 0))
    sum_ranks_pos = float(np.sum(ranks[y == 1]))
    u = sum_ranks_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def auroc_with_ci(
    scores: Iterable[float],
    labels: Iterable[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Observed AUROC plus a percentile bootstrap CI over questions."""
    s, y = _as_arrays(scores, labels)
    point = auroc(s, y)
    lower, upper, n_valid = bootstrap_auc_ci(
        s, y, n_bootstrap=n_bootstrap, seed=seed, alpha=alpha, return_valid_count=True
    )
    return {
        "auroc": point,
        "ci_lower": lower,
        "ci_upper": upper,
        "n": int(y.size),
        "n_bootstrap_valid": int(n_valid),
        "ci_includes_chance": bool(lower <= 0.5 <= upper),
    }


def bootstrap_auc_ci(
    scores: Iterable[float],
    labels: Iterable[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
    return_valid_count: bool = False,
):
    """Percentile bootstrap CI for AUROC, resampling *questions* with a fixed seed.

    Resamples whose labels collapse to a single class are skipped and counted;
    they are reported through ``n_bootstrap_valid`` so a tiny dataset cannot
    masquerade as a tight interval.
    """
    s, y = _as_arrays(scores, labels)
    _require_two_classes(y, "bootstrap AUROC")
    rng = np.random.default_rng(seed)
    n = y.size
    draws: List[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        ys = y[idx]
        if np.unique(ys).size < 2:
            continue
        draws.append(auroc(s[idx], ys))

    if not draws:
        raise ValueError(
            f"No valid bootstrap resample out of {n_bootstrap} contained both classes "
            f"(n={n}, positives={int(y.sum())})."
        )
    arr = np.asarray(draws)
    lower = float(np.quantile(arr, alpha / 2))
    upper = float(np.quantile(arr, 1 - alpha / 2))
    if return_valid_count:
        return lower, upper, len(draws)
    return lower, upper


# --------------------------------------------------------------------------- #
# Calibration: Platt scaling, ECE, Brier
# --------------------------------------------------------------------------- #


def platt_scaling(scores: Iterable[float], labels: Iterable[float]) -> Tuple[float, float]:
    """Fit ``sigma(a*s + b)`` by maximum likelihood; return ``(a, b)``.

    Platt's original maximum-likelihood fit (no smoothing), maximised with
    BFGS from the identity start. Must be fitted on the TriviaQA *validation*
    split only and then applied unchanged to every test set.
    """
    s, y = _as_arrays(scores, labels)
    _require_two_classes(y, "Platt scaling")
    x = s.astype(float)

    def negative_log_likelihood(params: np.ndarray) -> float:
        a, b = params
        z = a * x + b
        # log(1 + exp(-z)) written stably
        return float(np.sum(np.logaddexp(0.0, z) - y * z))

    def gradient(params: np.ndarray) -> np.ndarray:
        a, b = params
        z = a * x + b
        p = 1.0 / (1.0 + np.exp(-z))
        residual = p - y
        return np.array([np.sum(residual * x), np.sum(residual)])

    from scipy.optimize import minimize

    result = minimize(
        negative_log_likelihood,
        x0=np.array([1.0, 0.0]),
        jac=gradient,
        method="L-BFGS-B",
    )
    if not result.success:
        logger.warning("Platt scaling did not converge: %s", result.message)
    return float(result.x[0]), float(result.x[1])


def apply_platt(
    scores: Iterable[float], a: float, b: float
) -> np.ndarray:
    """Apply fitted Platt parameters, returning probabilities in ``[0, 1]``."""
    s = np.asarray(list(scores) if not isinstance(scores, np.ndarray) else scores, dtype=float)
    return 1.0 / (1.0 + np.exp(-(a * s + b)))


def ece(
    probs: Iterable[float],
    labels: Iterable[float],
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error.

    ``ECE = sum_b (|B_b| / n) * |acc_b - conf_b|`` with bins over ``[0, 1]``
    (equal width), ``conf_b`` the mean predicted probability of error and
    ``acc_b`` the observed error rate in the bin.
    """
    p, y = _as_arrays(probs, labels)
    if p.size == 0:
        raise ValueError("ECE requires at least one example")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("ECE expects calibrated probabilities in [0, 1]; got values outside")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # last bin is closed on the right
    bin_ids = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    total = float(p.size)
    value = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())
        if count == 0:
            continue
        conf = float(np.mean(p[mask]))
        acc = float(np.mean(y[mask]))
        value += (count / total) * abs(acc - conf)
    return float(value)


def brier_score(probs: Iterable[float], labels: Iterable[float]) -> float:
    """Brier score ``(1/n) sum_i (p_i - y_i)^2`` on probabilities in ``[0, 1]``."""
    p, y = _as_arrays(probs, labels)
    if p.size == 0:
        raise ValueError("Brier score requires at least one example")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Brier score expects probabilities in [0, 1]; got values outside")
    return float(np.mean((p - y) ** 2))


def reliability_data(
    probs: Iterable[float], labels: Iterable[float], n_bins: int = 10
) -> Dict[str, List[float]]:
    """Bin centres, observed error rates and counts for a reliability diagram."""
    p, y = _as_arrays(probs, labels)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    centres, observed, counts = [], [], []
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())
        centres.append(float(0.5 * (edges[b] + edges[b + 1])))
        counts.append(count)
        observed.append(float(np.mean(y[mask])) if count else float("nan"))
    return {"bin_centre": centres, "observed_error_rate": observed, "count": counts}


# --------------------------------------------------------------------------- #
# Selective prediction
# --------------------------------------------------------------------------- #


def _retained_order(scores: np.ndarray) -> np.ndarray:
    """Indices sorted from most-confident-correct to most-confident-wrong."""
    return np.argsort(scores, kind="mergesort")


def selective_risk(
    scores: Iterable[float],
    labels: Iterable[float],
    coverages: Sequence[float] = DEFAULT_COVERAGES,
) -> Dict[float, float]:
    """Error rate on the retained set at each coverage (lowest error scores kept)."""
    s, y = _as_arrays(scores, labels)
    order = _retained_order(s)
    n = y.size
    out: Dict[float, float] = {}
    for coverage in coverages:
        k = int(round(coverage * n))
        k = min(max(k, 1), n)
        out[float(coverage)] = float(np.mean(y[order[:k]]))
    return out


def selective_accuracy(
    scores: Iterable[float],
    labels: Iterable[float],
    coverages: Sequence[float] = DEFAULT_COVERAGES,
) -> Dict[float, float]:
    """Accuracy on the retained set at each coverage: ``1 - selective_risk``."""
    risk = selective_risk(scores, labels, coverages)
    return {c: 1.0 - r for c, r in risk.items()}


def aurac(
    scores: Iterable[float],
    labels: Iterable[float],
    n_points: int = 200,
) -> float:
    """Area Under the Risk-Coverage curve: ``integral_0^1 risk(c) dc``.

    Lower is better (0 = perfectly ranked every question). Trapezoidal rule
    over a dense coverage grid, so the value is deterministic.
    """
    s, y = _as_arrays(scores, labels)
    if y.size == 0:
        raise ValueError("AURAC requires at least one example")
    order = _retained_order(s)
    sorted_labels = y[order]
    cumulative_risk = np.cumsum(sorted_labels) / np.arange(1, y.size + 1)
    coverages = np.linspace(0.0, 1.0, n_points + 1)
    k = np.clip(np.ceil(coverages * y.size).astype(int), 1, y.size)
    risks = cumulative_risk[k - 1]
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy<2 fallback
    return float(trapezoid(risks, coverages))


def transfer_gap(in_domain_auroc: float, transfer_auroc: float) -> float:
    """``Delta_D = AUROC_inDomain(D) - AUROC_transfer(D)`` (positive = lost transfer)."""
    return float(in_domain_auroc - transfer_auroc)


def compute_metrics(
    scores: Iterable[float],
    labels: Iterable[float],
    *,
    probs: Iterable[float] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """One-shot metric bundle for a detector on one test set.

    ``probs`` (Platt-scaled probabilities of error) is only needed for the
    calibration metrics; without it ECE/Brier are omitted.
    """
    s, y, excluded = drop_nonfinite(scores, labels)
    out: Dict[str, float] = {
        "n": int(y.size),
        "n_excluded_nonfinite": excluded,
        "auroc": auroc(s, y),
        "aurac": aurac(s, y),
    }
    lower, upper, valid = bootstrap_auc_ci(
        s, y, n_bootstrap=n_bootstrap, seed=seed, return_valid_count=True
    )
    out.update(
        {
            "ci_lower": lower,
            "ci_upper": upper,
            "n_bootstrap_valid": valid,
            "ci_includes_chance": float(lower <= 0.5 <= upper),
        }
    )
    for coverage, accuracy in selective_accuracy(s, y).items():
        out[f"selective_accuracy@{coverage:g}"] = accuracy
    if probs is not None:
        p = np.asarray(list(probs) if not isinstance(probs, np.ndarray) else probs, dtype=float)
        p = p[np.isfinite(p)]
        if p.size == y.size:
            out["ece"] = ece(p, y)
            out["brier"] = brier_score(p, y)
        else:
            logger.warning("Platt probabilities dropped %d non-finite value(s)", y.size - p.size)
    return out
