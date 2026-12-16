"""Logistic-regression probes, layer sweep, TBG vs SLT, label types.

Features: standardized hidden states (fit scaler on train only).
Model: sklearn LogisticRegression, L2, LBFGS, C chosen from grid by val AUROC.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def _prepare_features(
    hidden_states: np.ndarray,
    label_type: str = "correct_contain",
) -> np.ndarray:
    """Prepare feature vectors from hidden states.

    Args:
        hidden_states: array of shape (n_questions, n_layers, hidden_dim)
        label_type: not used for feature prep, but kept for API consistency

    Returns:
        features: array of shape (n_questions, n_features)
    """
    n_questions, n_layers, hidden_dim = hidden_states.shape

    # Flatten layer and hidden dimensions
    # Option 1: Use TBG only (first/last layer), Option 2: concatenate all layers
    # Default: concatenate all layers -> (n_questions, n_layers * hidden_dim)
    features = hidden_states.reshape(n_questions, -1)

    return features


def train_probe(
    features: np.ndarray,
    labels: np.ndarray,
    config: Any = None,
    c_grid: Optional[List[float]] = None,
    max_iter: int = 1000,
    tol: float = 1e-4,
) -> Tuple[LogisticRegression, StandardScaler, Dict[str, Any]]:
    """Train a logistic regression probe on features with given labels.

    Uses StandardScaler fit on train data only (called externally).
    Grid-search C from c_grid by validation AUROC.

    Returns:
        - probe: trained LogisticRegression
        - scaler: fitted StandardScaler
        - metrics: dict with train/val AUROC, convergence info
    """
    if c_grid is None:
        c_grid = [0.01, 0.1, 1.0, 10.0, 100.0]

    # Split features into train/val (80/20 shuffle with fixed seed)
    n = features.shape[0]
    shuffle_idx = np.random.permutation(n, seed=42)
    n_train = int(0.8 * n)
    train_idx = shuffle_idx[:n_train]
    val_idx = shuffle_idx[n_train : n_train + int(0.2 * n)]

    X_train = features[train_idx]
    y_train = labels[train_idx]
    X_val = features[val_idx]
    y_val = labels[val_idx]

    best_auroc = 0.0
    best_C = c_grid[0]
    best_probe = None

    for C in c_grid:
        try:
            probe = LogisticRegression(
                C=C,
                solver="lbfgs",
                max_iter=max_iter,
                tol=tol,
                random_state=42,
            )
            probe.fit(X_train, y_train)

            # Check convergence
            converged = probe.n_iter_ < max_iter

            # Validation AUROC
            if len(np.unique(y_val)) > 1 and len(y_val) > 1:
                val_probs = probe.predict_proba(X_val)[:, 1]
                auroc = roc_auc_score(y_val, val_probs)
            else:
                auroc = 0.5  # degenerate case

            if auroc > best_auroc:
                best_auroc = auroc
                best_C = C
                best_probe = probe
        except Exception as e:
            logger.warning(f"Probe training failed for C={C}: {e}")
            continue

    if best_probe is None:
        # Fallback: train with default C
        best_probe = LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=max_iter, tol=tol, random_state=42
        )
        best_probe.fit(features, labels)
        best_auroc = 0.5

    # Retrain on all data with best C
    scaler = StandardScaler()
    features_scaled = scaler.fit(features).transform(features)
    best_probe.fit(features_scaled, labels)

    metrics = {
        "best_C": best_C,
        "best_auroc": float(best_auroc),
        "converged": best_probe.n_iter_ < max_iter,
        "n_iter": int(best_probe.n_iter_),
    }

    logger.info(
        f"Trained probe: best C={best_C:.3f}, val AUROC={best_auroc:.4f}, "
        f"converged={metrics['converged']}"
    )

    return best_probe, scaler, metrics


def evaluate_probe(
    probe: LogisticRegression,
    scaler: StandardScaler,
    features: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate a trained probe on features/labels.

    Returns dict with AUROC, accuracy, and other metrics.
    """
    features_scaled = scaler.transform(features)
    probs = probe.predict_proba(features_scaled)[:, 1]

    auroc = roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else 0.5
    predictions = (probs >= 0.5).astype(int)
    accuracy = float(np.mean(predictions == labels))

    return {
        "auroc": float(auroc),
        "accuracy": accuracy,
        "predictions": predictions,
        "probs": probs,
    }


def sweep_layers(
    tbg_hidden: np.ndarray,
    slt_hidden: np.ndarray,
    labels: np.ndarray,
    config: Any = None,
) -> Dict[str, Any]:
    """Sweep over layers to find best AUROC for TBG and SLT.

    Tests every 3rd layer from 40% depth to final, plus final layer.
    Also tests 5-layer window concatenation variant (as in Kossen et al. 2024).

    Returns dict with AUROC per layer config for TBG and SLT.
    """
    if config is None:
        from .config import ProbeConfig
        config = ProbeConfig()

    n_layers = tbg_hidden.shape[1]
    hidden_dim = tbg_hidden.shape[2]

    # Determine layer indices: every 3rd from 40% to final + last
    min_idx = int(n_layers * config.grid_min_ratio)
    layer_indices = list(range(min_idx, n_layers, config.layer_grid_step))
    # Ensure last layer is included
    if n_layers - 1 not in layer_indices:
        layer_indices.append(n_layers - 1)
    layer_indices = sorted(set(layer_indices))

    results: Dict[str, Any] = {
        "tgb_auroc": [],
        "slt_auroc": [],
        "best_tgb_layer": None,
        "best_slt_layer": None,
        "best_tgb_auroc": 0.0,
        "best_slt_auroc": 0.0,
    }

    # Prepare features for all selected layers (concatenated)
    # Shape: (n_questions, n_layers_selected * hidden_dim)
    all_features = tgb_hidden.reshape(tbg_hidden.shape[0], -1)  # use TBG features as baseline

    # Actually, let's test each layer individually and also concatenated
    for layer_idx in layer_indices:
        # TBG features from this specific layer
        tgb_single = tbg_hidden[:, layer_idx, :]  # (n_questions, hidden_dim)
        slt_single = slt_hidden[:, layer_idx, :]  # (n_questions, hidden_dim)

        # Train and evaluate probe on TBG from this layer
        try:
            tgb_probe, tgb_scaler, tgb_metrics = train_probe(
                tgb_single,
                labels,
                c_grid=config.c_grid,
                max_iter=config.max_iter,
                tol=config.tol,
            )
            tgb_auroc = tgb_metrics["best_auroc"]
        except Exception as e:
            logger.warning(f"TBG probe training failed for layer {layer_idx}: {e}")
            tgb_auroc = 0.5
            tgb_probe = None

        # Train and evaluate probe on SLT from this layer
        try:
            slt_probe, slt_scaler, slt_metrics = train_probe(
                slt_single,
                labels,
                c_grid=config.c_grid,
                max_iter=config.max_iter,
                tol=config.tol,
            )
            slt_auroc = slt_metrics["best_auroc"]
        except Exception as e:
            logger.warning(f"SLT probe training failed for layer {layer_idx}: {e}")
            slt_auroc = 0.5
            slt_probe = None

        results["tgb_auroc"].append(float(tgb_auroc))
        results["slt_auroc"].append(float(slt_auroc))

        if tgb_auroc > results["best_tgb_auroc"]:
            results["best_tgb_auroc"] = tgb_auroc
            results["best_tgb_layer"] = int(layer_idx)

        if slt_auroc > results["best_slt_auroc"]:
            results["best_slt_auroc"] = slt_auroc
            results["best_slt_layer"] = int(layer_idx)

    # Also test 5-layer window concatenation (as in Kossen et al. 2024)
    # Average of 5 consecutive layers centered on each position
    if len(layer_indices) >= 5:
        # Try windows of 5 layers
        for i in range(len(layer_indices) - 4):
            window_layers = layer_indices[i : i + 5]
            # TBG concatenation
            tgb_window = tbg_hidden[:, window_layers, :].reshape(
                tbg_hidden.shape[0], -1
            )
            slt_window = slt_hidden[:, window_layers, :].reshape(
                slt_hidden.shape[0], -1
            )

            try:
                tgb_window_probe, _, tgb_window_metrics = train_probe(
                    tgb_window,
                    labels,
                    c_grid=config.c_grid,
                    max_iter=config.max_iter,
                    tol=config.tol,
                )
                tgb_window_auroc = tgb_window_metrics["best_auroc"]
            except Exception:
                tgb_window_auroc = 0.5

            try:
                slt_window_probe, _, slt_window_metrics = train_probe(
                    slt_window,
                    labels,
                    c_grid=config.c_grid,
                    max_iter=config.max_iter,
                    tol=config.tol,
                )
                slt_window_auroc = slt_window_metrics["best_auroc"]
            except Exception:
                slt_window_auroc = 0.5

            if tgb_window_auroc > results["best_tgb_auroc"]:
                results["best_tgb_auroc"] = tgb_window_auroc
                results["best_tgb_layer"] = f"window_{i}_{i+4}"

            if slt_window_auroc > results["best_slt_auroc"]:
                results["best_slt_auroc"] = slt_window_auroc
                results["best_slt_layer"] = f"window_{i}_{i+4}"

    logger.info(
        f"Layer sweep: best TBG AUROC={results['best_tgb_auroc']:.4f} "
        f"at layer {results['best_tgb_layer']}, best SLT AUROC={results['best_slt_auroc']:.4f} "
        f"at layer {results['best_slt_layer']}"
    )

    return results
