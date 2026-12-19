"""Configuration loading, merging, and hashing for qprobe.

The YAML schema is authoritative and mirrors ``configs/default.yaml``::

    seed, device, fallback_device
    models:      {primary, fallback}
    datasets:    {triviaqa, hotpotqa, twikimultihop, musique}
    generation:  {max_new_tokens, temperature, top_p, top_k, batch_size,
                  attn_implementation, stop_at_newline}
    probes:      {layers, layer_grid_step, grid_min_ratio, grid_max_ratio,
                  l2_regularization, c_grid, max_iter, tol}
    sampling:    {n_samples, temperature, top_p, top_k, max_new_tokens}
    entailment:  {model_name, nli_batch_size, entailment_threshold}
    costs:       {track_wall_clock}
    output:      {results_dir, data_dir, figures_dir, tables_dir, models_dir}

Every section appears in :meth:`ExperimentConfig.to_dict` and therefore in the
config hash. Unknown keys (at the top level, inside a section, or inside a
``datasets.<name>`` block) raise :class:`ConfigError` instead of being silently
dropped: a typo in a config must never silently change the experiment.

No heavy dependency (torch / transformers / datasets) is imported here.
"""

from __future__ import annotations

import copy
import hashlib
import math
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import yaml

# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class ConfigError(ValueError):
    """Raised when a config file is malformed or contains unknown keys."""


# --------------------------------------------------------------------------- #
# Hashing / merging helpers
# --------------------------------------------------------------------------- #


def config_hash(cfg: Mapping[str, Any]) -> str:
    """Return a stable 16-hex-char SHA-256 prefix of a config mapping."""
    serialized = yaml.safe_dump(dict(cfg), sort_keys=True, default_flow_style=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def load_yaml(path: Path | str) -> Dict[str, Any]:
    """Load a YAML config file, returning a dict (empty file -> ``{}``)."""
    with open(path, "r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"{path}: top-level YAML value must be a mapping, got {type(loaded)}")
    return loaded


def merge_dicts(*dicts: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge mappings; later values take precedence."""
    result: Dict[str, Any] = {}
    for source in dicts:
        if not isinstance(source, Mapping):
            continue
        for key, value in source.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, Mapping):
                result[key] = merge_dicts(result[key], value)
            else:
                result[key] = copy.deepcopy(value)
    return result


def _check_unknown(section: str, raw: Mapping[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(
            f"Unknown key(s) {unknown} in config section {section!r}. "
            f"Allowed keys: {sorted(allowed)}"
        )


def _require_mapping(section: str, raw: Any) -> Dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ConfigError(f"Config section {section!r} must be a mapping, got {type(raw)}")
    return dict(raw)


# --------------------------------------------------------------------------- #
# Typed coercion: the dataclass annotations are authoritative
# --------------------------------------------------------------------------- #


def _coerce_scalar(path: str, value: Any, expected: Any) -> Any:
    if expected is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "yes", "1"}:
                return True
            if lowered in {"false", "no", "0"}:
                return False
        raise ConfigError(f"Config {path} must be a bool, got {value!r}")

    if expected is int:
        if isinstance(value, bool):
            raise ConfigError(f"Config {path} must be an int, got bool {value!r}")
        if isinstance(value, int):
            return int(value)
        if isinstance(value, float):
            if value.is_integer():
                return int(value)
        elif isinstance(value, str):
            text = value.strip()
            try:
                return int(text)
            except ValueError:
                try:
                    number = float(text)
                except ValueError:
                    number = None
                if number is not None and math.isfinite(number) and number.is_integer():
                    return int(number)
        raise ConfigError(
            f"Config {path} must be an int, got {value!r} ({type(value).__name__})"
        )

    if expected is float:
        if isinstance(value, bool):
            raise ConfigError(f"Config {path} must be a float, got bool {value!r}")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                f"Config {path} must be a float, got {value!r} ({type(value).__name__})"
            ) from exc
        if not math.isfinite(number):
            raise ConfigError(f"Config {path} must be a finite float, got {value!r}")
        return number

    if expected is str:
        if not isinstance(value, str):
            raise ConfigError(f"Config {path} must be a string, got {value!r}")
        return value

    raise ConfigError(f"Config {path} has an unsupported field type {expected!r}")


def _coerce_value(path: str, value: Any, expected: Any) -> Any:
    origin = typing.get_origin(expected)
    args = typing.get_args(expected)
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        concrete = [arg for arg in args if arg is not type(None)]
        if len(concrete) == 1:
            return _coerce_value(path, value, concrete[0])
        raise ConfigError(f"Config {path} has an unsupported union type {expected!r}")
    if origin in (list, tuple):
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"Config {path} must be a list, got {value!r}")
        element = args[0] if args else Any
        return [
            _coerce_value(f"{path}[{index}]", item, element)
            for index, item in enumerate(value)
        ]
    return _coerce_scalar(path, value, expected)


def _coerce_fields(cls: type, raw: Mapping[str, Any], section: str) -> Dict[str, Any]:
    """Coerce ``raw`` values to the types annotated on dataclass ``cls``.

    YAML's own typing is not trusted (PyYAML parses ``1e-4`` as a string), so
    every numeric field is converted to the dataclass's declared ``int`` /
    ``float`` here, with a ``ConfigError`` naming the offending key if that is
    impossible.
    """
    hints = typing.get_type_hints(cls)
    return {
        key: _coerce_value(f"{section}.{key}", value, hints[key])
        for key, value in raw.items()
    }


# --------------------------------------------------------------------------- #
# Section dataclasses
# --------------------------------------------------------------------------- #


@dataclass
class ModelsConfig:
    """Model registry entry names (see configs/models.yaml)."""

    primary: str = "qwen25_3b"
    fallback: str = "phi3_5_mini"

    ALLOWED = frozenset({"primary", "fallback"})

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ModelsConfig":
        raw = _require_mapping("models", raw)
        _check_unknown("models", raw, set(cls.ALLOWED))
        return cls(**_coerce_fields(cls, raw, "models"))

    def to_dict(self) -> Dict[str, Any]:
        return {"primary": self.primary, "fallback": self.fallback}


@dataclass
class DatasetSpec:
    """Per-dataset split sizes."""

    train_size: int = 500
    val_size: int = 200
    test_size: int = 1000
    include_yesno: bool = False

    ALLOWED = frozenset({"train_size", "val_size", "test_size", "include_yesno"})

    @classmethod
    def from_dict(cls, name: str, raw: Mapping[str, Any]) -> "DatasetSpec":
        section = f"datasets.{name}"
        raw = _require_mapping(section, raw)
        _check_unknown(section, raw, set(cls.ALLOWED))
        return cls(**_coerce_fields(cls, raw, section))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "train_size": self.train_size,
            "val_size": self.val_size,
            "test_size": self.test_size,
            "include_yesno": self.include_yesno,
        }


DATASET_NAMES: tuple[str, ...] = ("triviaqa", "hotpotqa", "twikimultihop", "musique")


@dataclass
class DatasetsConfig:
    """Split sizes for every dataset."""

    triviaqa: DatasetSpec = field(
        default_factory=lambda: DatasetSpec(train_size=2000, val_size=500, test_size=1000)
    )
    hotpotqa: DatasetSpec = field(
        default_factory=lambda: DatasetSpec(train_size=500, val_size=200, test_size=1000)
    )
    twikimultihop: DatasetSpec = field(
        default_factory=lambda: DatasetSpec(train_size=500, val_size=200, test_size=1000)
    )
    musique: DatasetSpec = field(
        default_factory=lambda: DatasetSpec(train_size=500, val_size=200, test_size=2000)
    )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "DatasetsConfig":
        raw = _require_mapping("datasets", raw)
        _check_unknown("datasets", raw, set(DATASET_NAMES))
        return cls(
            triviaqa=DatasetSpec.from_dict("triviaqa", raw.get("triviaqa", {})),
            hotpotqa=DatasetSpec.from_dict("hotpotqa", raw.get("hotpotqa", {})),
            twikimultihop=DatasetSpec.from_dict("twikimultihop", raw.get("twikimultihop", {})),
            musique=DatasetSpec.from_dict("musique", raw.get("musique", {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {name: getattr(self, name).to_dict() for name in DATASET_NAMES}

    def __getitem__(self, name: str) -> DatasetSpec:
        if name not in DATASET_NAMES:
            raise KeyError(f"Unknown dataset {name!r}; known: {DATASET_NAMES}")
        return getattr(self, name)


@dataclass
class GenerationConfig:
    """Greedy-generation settings."""

    max_new_tokens: int = 24
    temperature: float = 0.0
    top_p: float = 0.9
    top_k: int = 50
    batch_size: int = 8
    attn_implementation: str = "sdpa"
    stop_at_newline: bool = True

    ALLOWED = frozenset(
        {
            "max_new_tokens",
            "temperature",
            "top_p",
            "top_k",
            "batch_size",
            "attn_implementation",
            "stop_at_newline",
        }
    )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "GenerationConfig":
        raw = _require_mapping("generation", raw)
        _check_unknown("generation", raw, set(cls.ALLOWED))
        return cls(**_coerce_fields(cls, raw, "generation"))

    def to_dict(self) -> Dict[str, Any]:
        return {key: getattr(self, key) for key in sorted(self.ALLOWED)}


@dataclass
class ProbesConfig:
    """Probe training / layer sweep settings."""

    layers: Optional[List[int]] = None
    layer_grid_step: int = 3
    grid_min_ratio: float = 0.4
    grid_max_ratio: float = 1.0
    l2_regularization: float = 1.0
    c_grid: List[float] = field(default_factory=lambda: [0.01, 0.1, 1.0, 10.0, 100.0])
    max_iter: int = 1000
    tol: float = 1e-4

    ALLOWED = frozenset(
        {
            "layers",
            "layer_grid_step",
            "grid_min_ratio",
            "grid_max_ratio",
            "l2_regularization",
            "c_grid",
            "max_iter",
            "tol",
        }
    )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ProbesConfig":
        raw = _require_mapping("probes", raw)
        _check_unknown("probes", raw, set(cls.ALLOWED))
        return cls(**_coerce_fields(cls, raw, "probes"))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layers": self.layers,
            "layer_grid_step": self.layer_grid_step,
            "grid_min_ratio": self.grid_min_ratio,
            "grid_max_ratio": self.grid_max_ratio,
            "l2_regularization": self.l2_regularization,
            "c_grid": list(self.c_grid),
            "max_iter": self.max_iter,
            "tol": self.tol,
        }


@dataclass
class SamplingConfig:
    """N-sample settings for semantic entropy / self-consistency."""

    n_samples: int = 10
    temperature: float = 1.0
    top_p: float = 0.9
    top_k: int = 50
    max_new_tokens: int = 24

    ALLOWED = frozenset({"n_samples", "temperature", "top_p", "top_k", "max_new_tokens"})

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SamplingConfig":
        raw = _require_mapping("sampling", raw)
        _check_unknown("sampling", raw, set(cls.ALLOWED))
        return cls(**_coerce_fields(cls, raw, "sampling"))

    def to_dict(self) -> Dict[str, Any]:
        return {key: getattr(self, key) for key in sorted(self.ALLOWED)}


@dataclass
class EntailmentConfig:
    """DeBERTa-MNLI clustering settings."""

    model_name: str = "microsoft/deberta-large-mnli"
    nli_batch_size: int = 16
    entailment_threshold: float = 0.5

    ALLOWED = frozenset({"model_name", "nli_batch_size", "entailment_threshold"})

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "EntailmentConfig":
        raw = _require_mapping("entailment", raw)
        _check_unknown("entailment", raw, set(cls.ALLOWED))
        return cls(**_coerce_fields(cls, raw, "entailment"))

    def to_dict(self) -> Dict[str, Any]:
        return {key: getattr(self, key) for key in sorted(self.ALLOWED)}


@dataclass
class CostsConfig:
    """Cost tracking settings."""

    track_wall_clock: bool = True

    ALLOWED = frozenset({"track_wall_clock"})

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CostsConfig":
        raw = _require_mapping("costs", raw)
        _check_unknown("costs", raw, set(cls.ALLOWED))
        return cls(**_coerce_fields(cls, raw, "costs"))

    def to_dict(self) -> Dict[str, Any]:
        return {"track_wall_clock": self.track_wall_clock}


@dataclass
class OutputConfig:
    """Output directory layout."""

    results_dir: str = "./results"
    data_dir: str = "./results/data"
    figures_dir: str = "./results/figures"
    tables_dir: str = "./results/tables"
    models_dir: str = "./results/models"

    ALLOWED = frozenset({"results_dir", "data_dir", "figures_dir", "tables_dir", "models_dir"})

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "OutputConfig":
        raw = _require_mapping("output", raw)
        _check_unknown("output", raw, set(cls.ALLOWED))
        return cls(**_coerce_fields(cls, raw, "output"))

    def to_dict(self) -> Dict[str, Any]:
        return {key: getattr(self, key) for key in sorted(self.ALLOWED)}


# --------------------------------------------------------------------------- #
# Top-level config
# --------------------------------------------------------------------------- #

TOP_LEVEL_KEYS = (
    "seed",
    "device",
    "fallback_device",
    "models",
    "datasets",
    "generation",
    "probes",
    "sampling",
    "entailment",
    "costs",
    "output",
)

SECTION_TYPES = {
    "models": ModelsConfig,
    "datasets": DatasetsConfig,
    "generation": GenerationConfig,
    "probes": ProbesConfig,
    "sampling": SamplingConfig,
    "entailment": EntailmentConfig,
    "costs": CostsConfig,
    "output": OutputConfig,
}


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    seed: int = 42
    device: str = "cuda:0"
    fallback_device: str = "cuda:1"
    models: ModelsConfig = field(default_factory=ModelsConfig)
    datasets: DatasetsConfig = field(default_factory=DatasetsConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    probes: ProbesConfig = field(default_factory=ProbesConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    entailment: EntailmentConfig = field(default_factory=EntailmentConfig)
    costs: CostsConfig = field(default_factory=CostsConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ExperimentConfig":
        if not isinstance(raw, Mapping):
            raise ConfigError(f"Config must be a mapping, got {type(raw)}")
        _check_unknown("top level", raw, set(TOP_LEVEL_KEYS))

        cfg = cls(
            seed=_coerce_value("seed", raw.get("seed", 42), int),
            device=_coerce_value("device", raw.get("device", "cuda:0"), str),
            fallback_device=_coerce_value(
                "fallback_device", raw.get("fallback_device", "cuda:1"), str
            ),
        )
        cfg.models = ModelsConfig.from_dict(raw.get("models", {}))
        cfg.datasets = DatasetsConfig.from_dict(raw.get("datasets", {}))
        cfg.generation = GenerationConfig.from_dict(raw.get("generation", {}))
        cfg.probes = ProbesConfig.from_dict(raw.get("probes", {}))
        cfg.sampling = SamplingConfig.from_dict(raw.get("sampling", {}))
        cfg.entailment = EntailmentConfig.from_dict(raw.get("entailment", {}))
        cfg.costs = CostsConfig.from_dict(raw.get("costs", {}))
        cfg.output = OutputConfig.from_dict(raw.get("output", {}))
        return cfg

    @staticmethod
    def from_yaml(path: str | Path) -> "ExperimentConfig":
        """Load and validate an experiment config from a YAML file."""
        return ExperimentConfig.from_dict(load_yaml(path))

    def to_dict(self) -> Dict[str, Any]:
        """Serialize every section (used for the manifest and the hash)."""
        return {
            "seed": self.seed,
            "device": self.device,
            "fallback_device": self.fallback_device,
            "models": self.models.to_dict(),
            "datasets": self.datasets.to_dict(),
            "generation": self.generation.to_dict(),
            "probes": self.probes.to_dict(),
            "sampling": self.sampling.to_dict(),
            "entailment": self.entailment.to_dict(),
            "costs": self.costs.to_dict(),
            "output": self.output.to_dict(),
        }

    def hash(self) -> str:
        """Stable config hash for the run manifest."""
        return config_hash(self.to_dict())

    def with_overrides(self, overrides: Mapping[str, Any]) -> "ExperimentConfig":
        """Return a new config with a deep-merged override mapping applied."""
        merged = merge_dicts(self.to_dict(), overrides)
        return ExperimentConfig.from_dict(merged)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate a config from ``path``."""
    return ExperimentConfig.from_yaml(path)


#: Repo root, computed from this file (``<root>/src/qprobe/config.py``).
REPO_ROOT = Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    """Path to the checked-in default config."""
    return REPO_ROOT / "configs" / "default.yaml"
