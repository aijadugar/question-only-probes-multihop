"""Logistic-regression probes: fit, layer sweep, transfer.

Leakage rules, enforced by construction (and by ``tests/test_probes.py``):

1. the ``StandardScaler`` is fitted on **train** features only;
2. ``C`` is chosen by **validation** AUROC only, and the returned estimator is
   the one fitted on train with that ``C``;
3. the **layer** is chosen on TriviaQA validation only;
4. :func:`transfer_scores` takes features, never labels -- target labels are
   only ever used to score a probe that is already frozen.

The model is sklearn's L2-regularised logistic regression::

    min_w  0.5 * ||w||^2 + C * sum_i log(1 + exp(-y_i (w^T z_i + b)))

so ``lambda`` in the paper's objective is ``1 / C``. ``ProbesConfig.l2_regularization``
is the fallback lambda used when ``c_grid`` is empty.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .metrics import auroc as tie_aware_auroc

logger = logging.getLogger(__name__)

DEFAULT_C_GRID: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)


@dataclass
class ProbeModel:
    """A fitted probe plus everything needed to reproduce its scores."""

    scaler: StandardScaler
    clf: LogisticRegression
    C: float
    layer: Optional[int] = None
    val_auroc: float = float("nan")
    train_auroc: float = float("nan")
    n_train: int = 0
    n_val: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """P(wrong | features) after train-fitted standardization."""
        scaled = self.scaler.transform(np.asarray(features, dtype=np.float64))
        return self.clf.predict_proba(scaled)[:, 1]

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "C": self.C,
            "lambda": 1.0 / self.C if self.C else float("inf"),
            "layer": self.layer,
            "val_auroc": self.val_auroc,
            "train_auroc": self.train_auroc,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "coef_norm": float(np.linalg.norm(self.clf.coef_)),
            "intercept": float(self.clf.intercept_[0]),
            **self.extra,
        }


def _check_labels(y: np.ndarray, name: str) -> None:
    unique = np.unique(y)
    if unique.size < 2:
        raise ValueError(
            f"{name} labels contain a single class ({unique.tolist()}); "
            "fit a probe only on a split with both correct and wrong answers."
        )


def fit_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    l2_regularization: float = 1.0,
    max_iter: int = 1000,
    tol: float = 1e-4,
    seed: int = 42,
    layer: Optional[int] = None,
) -> ProbeModel:
    """Fit on train, choose ``C`` on validation; return the chosen estimator."""
    X_train = np.asarray(X_train, dtype=np.float64)
    X_val = np.asarray(X_val, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=int)
    y_val = np.asarray(y_val, dtype=int)
    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError(
            f"train/val feature width mismatch: {X_train.shape[1]} vs {X_val.shape[1]}"
        )
    _check_labels(y_train, "train")
    _check_labels(y_val, "validation")

    grid = [float(c) for c in c_grid] if c_grid else [1.0 / float(l2_regularization)]

    scaler = StandardScaler().fit(X_train)  # train only
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    best_c = grid[0]
    best_val = -np.inf
    best_clf: Optional[LogisticRegression] = None
    for c in grid:
        clf = LogisticRegression(
            C=c,
            solver="lbfgs",
            max_iter=max_iter,
            tol=tol,
            random_state=seed,
        )
        clf.fit(X_train_scaled, y_train)
        val_scores = clf.predict_proba(X_val_scaled)[:, 1]
        val_auroc = float(roc_auc_score(y_val, val_scores))
        logger.debug("C=%g -> val AUROC=%.4f", c, val_auroc)
        if val_auroc > best_val + 1e-12:  # strict: ties keep the smaller C
            best_val, best_c, best_clf = val_auroc, c, clf

    assert best_clf is not None
    train_auroc = float(roc_auc_score(y_train, best_clf.predict_proba(X_train_scaled)[:, 1]))
    return ProbeModel(
        scaler=scaler,
        clf=best_clf,
        C=best_c,
        layer=layer,
        val_auroc=float(best_val),
        train_auroc=train_auroc,
        n_train=int(y_train.size),
        n_val=int(y_val.size),
    )


def score_probe(probe: ProbeModel, features: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Evaluate a *frozen* probe on held-out features (labels used only to score)."""
    labels = np.asarray(labels, dtype=int)
    scores = probe.predict_proba(features)
    return {
        "auroc": tie_aware_auroc(scores, labels),
        "n": int(labels.size),
        "n_wrong": int(labels.sum()),
    }


def transfer_scores(probe: ProbeModel, features: np.ndarray) -> np.ndarray:
    """Error scores on a target set. By design there is no label argument."""
    return probe.predict_proba(features)


def layer_auroc_curve(
    features_by_layer: Mapping[int, np.ndarray],
    y_train: np.ndarray,
    y_val: np.ndarray,
    *,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    l2_regularization: float = 1.0,
    max_iter: int = 1000,
    tol: float = 1e-4,
    seed: int = 42,
) -> Dict[int, float]:
    """Validation AUROC for a probe at each candidate layer."""
    curve: Dict[int, float] = {}
    n_train = len(y_train)
    n_val = len(y_val)
    for layer, features in features_by_layer.items():
        features = np.asarray(features)
        if features.shape[0] != n_train + n_val:
            raise ValueError(
                f"layer {layer}: expected {n_train + n_val} stacked rows, got {features.shape[0]}"
            )
        probe = fit_probe(
            features[:n_train],
            y_train,
            features[n_train:],
            y_val,
            c_grid=c_grid,
            l2_regularization=l2_regularization,
            max_iter=max_iter,
            tol=tol,
            seed=seed,
            layer=layer,
        )
        curve[int(layer)] = probe.val_auroc
    return curve


def choose_layer(curve: Mapping[int, float]) -> int:
    """Layer with the best validation AUROC (lowest index on ties)."""
    if not curve:
        raise ValueError("Empty layer curve; nothing to choose")
    return max(sorted(curve), key=lambda layer: curve[layer])


def split_train_val(
    features: np.ndarray, labels: np.ndarray, *, val_fraction: float = 0.2, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic shuffled train/val split (used only when a val set is absent)."""
    n = len(labels)
    if n < 2:
        raise ValueError("need at least 2 examples to split")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_val = max(1, int(round(val_fraction * n)))
    n_val = min(n_val, n - 1)
    val_idx = order[:n_val]
    train_idx = order[n_val:]
    return features[train_idx], labels[train_idx], features[val_idx], labels[val_idx]


def sweep_layers(
    tbg: np.ndarray,
    slt: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    layers: Iterable[int],
    **fit_kwargs: Any,
) -> Dict[str, Any]:
    """Fit TBG and SLT probes at every layer; return curves and best layers.

    ``tbg``/``slt`` have shape ``(n, n_layers, hidden_dim)`` and are stacked
    as train rows then validation rows.
    """
    layer_list = list(layers)
    if tbg.shape[1] != len(layer_list) or slt.shape[1] != len(layer_list):
        raise ValueError("layer axis does not match the provided layer list")
    tbg_curve = layer_auroc_curve(
        {layer: tbg[:, slot, :] for slot, layer in enumerate(layer_list)},
        y_train,
        y_val,
        **fit_kwargs,
    )
    slt_curve = layer_auroc_curve(
        {layer: slt[:, slot, :] for slot, layer in enumerate(layer_list)},
        y_train,
        y_val,
        **fit_kwargs,
    )
    return {
        "tbg_curve": tbg_curve,
        "slt_curve": slt_curve,
        "best_tbg_layer": choose_layer(tbg_curve),
        "best_slt_layer": choose_layer(slt_curve),
        "best_tbg_val_auroc": tbg_curve[choose_layer(tbg_curve)],
        "best_slt_val_auroc": slt_curve[choose_layer(slt_curve)],
    }


# --------------------------------------------------------------------------- #
# Backwards-compatible thin wrappers (older call sites)
# --------------------------------------------------------------------------- #


def train_probe(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    max_iter: int = 1000,
    tol: float = 1e-4,
    val_fraction: float = 0.2,
    seed: int = 42,
    **kwargs: Any,
) -> Tuple[ProbeModel, Dict[str, Any]]:
    """Fit using an internal deterministic train/val split (legacy helper)."""
    X_tr, y_tr, X_va, y_va = split_train_val(
        np.asarray(features), np.asarray(labels), val_fraction=val_fraction, seed=seed
    )
    probe = fit_probe(
        X_tr, y_tr, X_va, y_va, c_grid=c_grid, max_iter=max_iter, tol=tol, seed=seed
    )
    return probe, probe.to_metadata()


def evaluate_probe(
    probe: ProbeModel, features: np.ndarray, labels: np.ndarray
) -> Dict[str, Any]:
    """Score a frozen probe (legacy helper)."""
    scores = probe.predict_proba(features)
    predictions = (scores >= 0.5).astype(int)
    labels = np.asarray(labels, dtype=int)
    return {
        "auroc": float(roc_auc_score(labels, scores)) if np.unique(labels).size > 1 else float("nan"),
        "accuracy": float(np.mean(predictions == labels)),
        "predictions": predictions,
        "probs": scores,
    }
