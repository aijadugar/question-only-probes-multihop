"""Probe fitting: scaler train-only, C on validation only, no target labels in transfer."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from qprobe.probes import (
    ProbeModel,
    choose_layer,
    evaluate_probe,
    fit_probe,
    layer_auroc_curve,
    score_probe,
    split_train_val,
    sweep_layers,
    train_probe,
    transfer_scores,
)


def separable(n: int, dim: int, shift: float = 0.0, seed: int = 0, noise: float = 0.3):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, size=n)
    features = rng.normal(size=(n, dim)) + labels[:, None] * 2.0 + shift
    features += rng.normal(scale=noise, size=(n, dim))
    return features, labels


def test_scaler_is_fitted_on_train_only():
    """A wildly shifted validation set must not move the scaler."""
    X_train, y_train = separable(200, 4, shift=0.0, seed=1)
    X_val, y_val = separable(200, 4, shift=50.0, seed=2)
    probe = fit_probe(X_train, y_train, X_val, y_val)
    assert np.allclose(probe.scaler.mean_, X_train.mean(axis=0))
    assert not np.allclose(probe.scaler.mean_, np.concatenate([X_train, X_val]).mean(axis=0))


def test_c_is_chosen_on_validation_only():
    X_train, y_train = separable(300, 4, seed=5)
    X_val, y_val = separable(200, 4, seed=6)
    probe = fit_probe(X_train, y_train, X_val, y_val, c_grid=[0.001, 1000.0])
    assert probe.C in (0.001, 1000.0)
    # validation AUROC must be the one reported for the chosen C
    from sklearn.metrics import roc_auc_score

    scaled = probe.scaler.transform(X_val)
    assert probe.val_auroc == pytest.approx(
        roc_auc_score(y_val, probe.clf.predict_proba(scaled)[:, 1])
    )


def test_changing_validation_labels_can_change_c_but_not_the_scaler():
    X_train, y_train = separable(300, 3, seed=7)
    X_val, y_val = separable(200, 3, seed=8, noise=1.5)
    first = fit_probe(X_train, y_train, X_val, y_val, c_grid=[0.001, 1.0, 1000.0])
    flipped = fit_probe(X_train, y_train, X_val, 1 - y_val, c_grid=[0.001, 1.0, 1000.0])
    assert np.allclose(first.scaler.mean_, flipped.scaler.mean_)
    assert np.allclose(first.scaler.scale_, flipped.scaler.scale_)


def test_test_labels_never_influence_the_fitted_model():
    X_train, y_train = separable(300, 4, seed=11)
    X_val, y_val = separable(200, 4, seed=12)
    probe = fit_probe(X_train, y_train, X_val, y_val)
    X_test, y_test = separable(150, 4, seed=13)
    scores_one = transfer_scores(probe, X_test)
    _ = score_probe(probe, X_test, y_test)
    scores_two = transfer_scores(probe, X_test)
    assert np.array_equal(scores_one, scores_two)


def test_transfer_scores_signature_has_no_labels():
    parameters = inspect.signature(transfer_scores).parameters
    assert list(parameters) == ["probe", "features"]


def test_choose_layer_uses_the_curve_it_is_given():
    curve = {3: 0.61, 7: 0.88, 11: 0.7}
    assert choose_layer(curve) == 7
    assert choose_layer({5: 0.6, 2: 0.6}) == 2  # ties -> lowest index
    with pytest.raises(ValueError):
        choose_layer({})


def test_layer_auroc_curve_and_best_layer_selection():
    """Only the mid layer encodes the label; the curve must find it there."""
    rng = np.random.default_rng(21)
    n_train, n_val = 240, 120
    y = np.concatenate([rng.integers(0, 2, n_train), rng.integers(0, 2, n_val)])
    features = np.zeros((n_train + n_val, 3, 5))
    features[:, 0, :] = rng.normal(size=(n_train + n_val, 5))  # noise
    features[:, 1, :] = rng.normal(size=(n_train + n_val, 5)) + y[:, None] * 2.5  # signal
    features[:, 2, :] = rng.normal(size=(n_train + n_val, 5)) * 0.5  # noise

    curve = layer_auroc_curve(
        {layer: features[:, layer, :] for layer in range(3)},
        y[:n_train],
        y[n_train:],
        c_grid=[1.0],
        max_iter=500,
    )
    assert choose_layer(curve) == 1
    assert curve[1] > curve[0]


def test_layer_auroc_curve_rejects_wrong_row_count():
    with pytest.raises(ValueError, match="stacked rows"):
        layer_auroc_curve({0: np.zeros((5, 3))}, np.array([0, 1]), np.array([1, 0]))


def test_sweep_layers_returns_both_probes():
    rng = np.random.default_rng(3)
    n_train, n_val = 200, 100
    y = np.concatenate([rng.integers(0, 2, n_train), rng.integers(0, 2, n_val)])
    tbg = rng.normal(size=(n_train + n_val, 2, 6))
    slt = rng.normal(size=(n_train + n_val, 2, 6)) + y[:, None, None] * 1.5
    result = sweep_layers(
        tbg, slt, y[:n_train], y[n_train:], layers=[0, 1], c_grid=[1.0], max_iter=300
    )
    assert set(result) >= {"tbg_curve", "slt_curve", "best_tbg_layer", "best_slt_layer"}
    assert result["best_slt_val_auroc"] >= result["best_tbg_val_auroc"]


def test_fit_probe_requires_both_classes():
    X = np.zeros((10, 3))
    y = np.zeros(10, dtype=int)
    with pytest.raises(ValueError, match="single class"):
        fit_probe(X, y, X, np.array([0, 1] * 5))


def test_split_train_val_is_deterministic_and_disjoint():
    X, y = separable(50, 3, seed=4)
    a = split_train_val(X, y, seed=1)
    b = split_train_val(X, y, seed=1)
    for left, right in zip(a, b, strict=True):
        assert np.array_equal(left, right)
    assert a[0].shape[0] + a[2].shape[0] == 50


def test_probe_metadata_carries_the_fit_information():
    X_train, y_train = separable(120, 3, seed=31)
    X_val, y_val = separable(60, 3, seed=32)
    probe = fit_probe(X_train, y_train, X_val, y_val, layer=7)
    metadata = probe.to_metadata()
    assert metadata["layer"] == 7
    assert metadata["n_train"] == 120 and metadata["n_val"] == 60
    assert metadata["lambda"] == pytest.approx(1.0 / probe.C)


def test_legacy_helpers_still_work():
    X, y = separable(120, 3, seed=41)
    probe, metadata = train_probe(X, y, c_grid=[1.0])
    assert isinstance(probe, ProbeModel)
    assert "best_C" in metadata or "C" in metadata
    payload = evaluate_probe(probe, X, y)
    assert 0.0 <= payload["auroc"] <= 1.0
    assert payload["predictions"].shape == y.shape
