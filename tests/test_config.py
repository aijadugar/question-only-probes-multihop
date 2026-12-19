"""Config loader: every YAML key is read, unknown keys raise, hash tracks values."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from qprobe.config import (
    ConfigError,
    ExperimentConfig,
    config_hash,
    load_config,
    load_yaml,
    merge_dicts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"

REQUIRED_SECTIONS = (
    "models",
    "datasets",
    "generation",
    "probes",
    "sampling",
    "entailment",
    "costs",
    "output",
)


def test_default_config_loads_without_error():
    cfg = load_config(DEFAULT_CONFIG)
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.seed == 42


def test_to_dict_contains_every_section():
    cfg = load_config(DEFAULT_CONFIG)
    payload = cfg.to_dict()
    for section in REQUIRED_SECTIONS:
        assert section in payload, f"{section} missing from to_dict()"
    for key in ("seed", "device", "fallback_device"):
        assert key in payload


def test_yaml_keys_match_dataclass_sections():
    """Every section in the YAML is read by the loader (no silently ignored keys)."""
    raw = load_yaml(DEFAULT_CONFIG)
    assert set(raw) <= set(ExperimentConfig.from_dict({}).to_dict()), (
        "YAML declares top-level keys the loader does not read"
    )
    for section in REQUIRED_SECTIONS:
        assert section in raw, f"configs/default.yaml is missing section {section!r}"


@pytest.mark.parametrize(
    "override",
    [
        {"seed": 7},
        {"generation": {"batch_size": 3}},
        {"probes": {"c_grid": [0.5]}},
        {"sampling": {"n_samples": 4}},
        {"entailment": {"nli_batch_size": 2}},
        {"costs": {"track_wall_clock": False}},
        {"datasets": {"hotpotqa": {"test_size": 17}}},
        {"datasets": {"hotpotqa": {"include_yesno": True}}},
        {"output": {"results_dir": "./elsewhere"}},
        {"device": "cpu"},
    ],
)
def test_override_changes_value_and_hash(override):
    base = load_config(DEFAULT_CONFIG)
    merged = merge_dicts(base.to_dict(), override)
    changed = ExperimentConfig.from_dict(merged)

    def dig(payload, path):
        node = payload
        for part in path:
            node = node[part]
        return node

    def path_of(mapping, prefix=()):
        for key, value in mapping.items():
            if isinstance(value, dict):
                yield from path_of(value, prefix + (key,))
            else:
                yield prefix + (key,)

    flat_base, flat_changed = base.to_dict(), changed.to_dict()
    changed_paths = [p for p in path_of(override) if dig(flat_base, p) != dig(flat_changed, p)]
    assert changed_paths, f"override {override} changed nothing in to_dict()"
    assert changed.hash() != base.hash(), f"override {override} did not change the config hash"


def test_unknown_top_level_key_raises():
    with pytest.raises(ConfigError, match="Unknown key"):
        ExperimentConfig.from_dict({"not_a_key": 1})


def test_unknown_nested_key_raises():
    with pytest.raises(ConfigError, match="generation"):
        ExperimentConfig.from_dict({"generation": {"max_tokens": 10}})
    with pytest.raises(ConfigError, match="datasets.hotpotqa"):
        ExperimentConfig.from_dict({"datasets": {"hotpotqa": {"nope": 1}}})
    with pytest.raises(ConfigError, match="probes"):
        ExperimentConfig.from_dict({"probes": {"learning_rate": 0.1}})


def test_config_hash_is_stable_and_order_independent():
    cfg = load_config(DEFAULT_CONFIG)
    assert cfg.hash() == load_config(DEFAULT_CONFIG).hash()
    shuffled = dict(reversed(list(cfg.to_dict().items())))
    assert config_hash(shuffled) == cfg.hash()


def test_merge_dicts_is_recursive_and_does_not_mutate():
    original = {"a": {"b": 1, "c": 2}, "d": 3}
    snapshot = copy.deepcopy(original)
    merged = merge_dicts(original, {"a": {"b": 9}})
    assert merged == {"a": {"b": 9, "c": 2}, "d": 3}
    assert original == snapshot


def test_config_round_trips_through_yaml(tmp_path):
    cfg = load_config(DEFAULT_CONFIG)
    path = tmp_path / "round_trip.yaml"
    path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=True), encoding="utf-8")
    reloaded = ExperimentConfig.from_yaml(path)
    assert reloaded.to_dict() == cfg.to_dict()
    assert reloaded.hash() == cfg.hash()


def test_with_overrides_returns_a_new_config():
    cfg = load_config(DEFAULT_CONFIG)
    changed = cfg.with_overrides({"seed": 99})
    assert changed.seed == 99
    assert cfg.seed == 42


def test_dataset_spec_lookup():
    cfg = load_config(DEFAULT_CONFIG)
    assert cfg.datasets["triviaqa"].train_size == 2000
    with pytest.raises(KeyError):
        cfg.datasets["nope"]


def test_empty_yaml_uses_defaults(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    cfg = ExperimentConfig.from_yaml(path)
    assert cfg.seed == 42
    assert cfg.sampling.n_samples == 10


# --------------------------------------------------------------------------- #
# Numeric coercion (PyYAML safe_load parses `1e-4` as a string)
# --------------------------------------------------------------------------- #


def test_default_config_tol_is_a_float_from_yaml_safe_load():
    """configs/default.yaml must use a dotted exponent and load tol as a float."""
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    assert isinstance(raw["probes"]["tol"], float), (
        f"YAML parsed tol as {type(raw['probes']['tol']).__name__}: use 1.0e-4"
    )
    assert raw["probes"]["tol"] == pytest.approx(1e-4)

    cfg = ExperimentConfig.from_dict(raw)
    assert isinstance(cfg.probes.tol, float)
    assert cfg.probes.tol == pytest.approx(1e-4)


def test_no_config_yaml_has_exponent_strings():
    """Every number in configs/*.yaml must parse as a number, not a string."""
    for path in sorted((REPO_ROOT / "configs").glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

        def walk(node, where):
            if isinstance(node, dict):
                for key, value in node.items():
                    yield from walk(value, f"{where}.{key}")
            elif isinstance(node, list):
                for index, value in enumerate(node):
                    yield from walk(value, f"{where}[{index}]")
            elif isinstance(node, str):
                yield where, node

        for where, text in walk(raw, path.name):
            try:
                float(text)
            except ValueError:
                continue
            raise AssertionError(
                f"{where} is the string {text!r}; PyYAML 1.1 would not parse it as a number"
            )


def test_numeric_strings_are_coerced_to_dataclass_types():
    cfg = ExperimentConfig.from_dict(
        {
            "seed": "7",
            "probes": {
                "tol": "1e-4",
                "max_iter": "250",
                "c_grid": ["0.5", 1],
                "layers": ["3", 5],
            },
            "generation": {"max_new_tokens": "32", "temperature": "0.5"},
            "sampling": {"n_samples": "4"},
            "entailment": {"entailment_threshold": "0.7"},
        }
    )
    assert cfg.seed == 7 and isinstance(cfg.seed, int)
    assert isinstance(cfg.probes.tol, float) and cfg.probes.tol == pytest.approx(1e-4)
    assert cfg.probes.max_iter == 250
    assert cfg.probes.c_grid == [0.5, 1.0]
    assert cfg.probes.layers == [3, 5]
    assert cfg.generation.max_new_tokens == 32
    assert cfg.generation.temperature == pytest.approx(0.5)
    assert cfg.sampling.n_samples == 4
    assert cfg.entailment.entailment_threshold == pytest.approx(0.7)


def test_unconvertible_numeric_value_raises_a_clear_error():
    with pytest.raises(ConfigError, match="probes.tol"):
        ExperimentConfig.from_dict({"probes": {"tol": "not-a-number"}})
    with pytest.raises(ConfigError, match="generation.max_new_tokens"):
        ExperimentConfig.from_dict({"generation": {"max_new_tokens": "abc"}})
    with pytest.raises(ConfigError, match="probes.c_grid"):
        ExperimentConfig.from_dict({"probes": {"c_grid": ["0.1", "nope"]}})
    with pytest.raises(ConfigError, match="probes.tol"):
        ExperimentConfig.from_dict({"probes": {"tol": float("nan")}})
    with pytest.raises(ConfigError, match="generation.batch_size"):
        ExperimentConfig.from_dict({"generation": {"batch_size": 2.5}})
    with pytest.raises(ConfigError, match="costs.track_wall_clock"):
        ExperimentConfig.from_dict({"costs": {"track_wall_clock": "maybe"}})


def test_logistic_regression_fits_with_the_default_probe_config():
    """The real sklearn estimator accepts the config values (unmarked, CPU)."""
    from sklearn.linear_model import LogisticRegression

    cfg = load_config(DEFAULT_CONFIG)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5))
    y = (X[:, 0] + rng.normal(0.0, 0.3, size=60) > 0).astype(int)
    for c in cfg.probes.c_grid:
        clf = LogisticRegression(
            C=c,
            solver="lbfgs",
            max_iter=cfg.probes.max_iter,
            tol=cfg.probes.tol,
            random_state=cfg.seed,
        )
        clf.fit(X, y)
        assert clf.coef_.shape == (1, 5)
