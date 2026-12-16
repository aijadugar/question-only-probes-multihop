"""Configuration loading, merging, and hashing for qprobe."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def config_hash(cfg: dict) -> str:
    """Compute a hash of the config dict for manifest tracking."""
    serialized = yaml.dump(cfg, sort_keys=True, default_flow_style=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def load_yaml(path: Path | str) -> dict:
    """Load a YAML config file."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def merge_dicts(*dicts: dict) -> dict:
    """Merge multiple dicts recursively; later values take precedence."""
    result: dict = {}
    for d in dicts:
        if not isinstance(d, dict):
            continue
        for k, v in d.items():
            if (
                k in result
                and isinstance(result[k], dict)
                and isinstance(v, dict)
            ):
                result[k] = merge_dicts(result[k], v)
            else:
                result[k] = v
    return result


@dataclass
class ProbeConfig:
    """Configuration for probe training."""

    layer_grid_step: int = 3
    grid_min_ratio: float = 0.4
    grid_max_ratio: float = 1.0
    l2_regularization: float = 1.0
    c_grid: list[float] | None = field(default_factory=lambda: [0.01, 0.1, 1.0, 10.0, 100.0])
    max_iter: int = 1000
    tol: float = 1e-4


@dataclass
class DataConfig:
    """Configuration for data loading and splitting."""

    triviaqa_train_size: int = 2000
    triviaqa_val_size: int = 500
    triviaqa_test_size: int = 1000
    hotpotqa_train_size: int = 500
    hotpotqa_val_size: int = 200
    hotpotqa_test_size: int = 1000
    hotpotqa_include_yesno: bool = False
    twikimultihop_train_size: int = 500
    twikimultihop_val_size: int = 200
    twikimultihop_test_size: int = 1000
    musique_train_size: int = 500
    musique_val_size: int = 200
    musique_test_size: int = 2000


@dataclass
class GenerationConfig:
    """Configuration for LLM generation."""

    max_new_tokens: int = 24
    temperature: float = 0.0
    top_p: float = 0.9
    top_k: int = 50
    batch_size: int = 8
    attn_implementation: str = "sdpa"
    stop_at_newline: bool = True


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    seed: int = 42
    device: str = "cuda:0"
    fallback_device: str = "cuda:1"
    results_dir: str = "./results"
    data_dir: str = "./results/data"
    figures_dir: str = "./results/figures"
    tables_dir: str = "./results/tables"
    models_dir: str = "./results/models"
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    data: DataConfig = field(default_factory=DataConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    @staticmethod
    def from_yaml(path: str | Path) -> "ExperimentConfig":
        """Load experiment config from a YAML file."""
        raw = load_yaml(Path(path))
        # Nested dataclass merging
        probe_raw = raw.pop("probe", {})
        generation_raw = raw.pop("generation", {})
        data_raw = raw.pop("data", {})
        # Defaults merged with loaded values
        probe_cfg = ProbeConfig(**probe_raw)
        generation_cfg = GenerationConfig(**generation_raw)
        data_cfg = DataConfig(**data_raw)
        # Merge remaining top-level keys
        merged = ExperimentConfig.__dict__  # just for type hint
        return ExperimentConfig(
            seed=raw.get("seed", 42),
            device=raw.get("device", "cuda:0"),
            fallback_device=raw.get("fallback_device", "cuda:1"),
            results_dir=raw.get("results_dir", "./results"),
            data_dir=raw.get("data_dir", "./results/data"),
            figures_dir=raw.get("figures_dir", "./results/figures"),
            tables_dir=raw.get("tables_dir", "./results/tables"),
            models_dir=raw.get("models_dir", "./results/models"),
            probe=probe_cfg,
            data=data_cfg,
            generation=generation_cfg,
        )

    def to_dict(self) -> dict:
        """Convert to dict for hashing and serialization."""
        return {
            "seed": self.seed,
            "device": self.device,
            "fallback_device": self.fallback_device,
            "results_dir": self.results_dir,
            "data_dir": self.data_dir,
            "figures_dir": self.figures_dir,
            "tables_dir": self.tables_dir,
            "models_dir": self.models_dir,
            "probe": {
                "layer_grid_step": self.probe.layer_grid_step,
                "grid_min_ratio": self.probe.grid_min_ratio,
                "grid_max_ratio": self.probe.grid_max_ratio,
                "l2_regularization": self.probe.l2_regularization,
                "c_grid": self.probe.c_grid,
                "max_iter": self.probe.max_iter,
                "tol": self.probe.tol,
            },
            "data": {
                "triviaqa_train_size": self.data.triviaqa_train_size,
                "triviaqa_val_size": self.data.triviaqa_val_size,
                "triviaqa_test_size": self.data.triviaqa_test_size,
                "hotpotqa_train_size": self.data.hotpotqa_train_size,
                "hotpotqa_val_size": self.data.hotpotqa_val_size,
                "hotpotqa_test_size": self.data.hotpotqa_test_size,
                "hotpotqa_include_yesno": self.data.hotpotqa_include_yesno,
                "twikimultihop_train_size": self.data.twikimultihop_train_size,
                "twikimultihop_val_size": self.data.twikimultihop_val_size,
                "twikimultihop_test_size": self.data.twikimultihop_test_size,
                "musique_train_size": self.data.musique_train_size,
                "musique_val_size": self.data.musique_val_size,
                "musique_test_size": self.data.musique_test_size,
            },
            "generation": {
                "max_new_tokens": self.generation.max_new_tokens,
                "temperature": self.generation.temperature,
                "top_p": self.generation.top_p,
                "top_k": self.generation.top_k,
                "batch_size": self.generation.batch_size,
                "attn_implementation": self.generation.attn_implementation,
                "stop_at_newline": self.generation.stop_at_newline,
            },
        }

    def hash(self) -> str:
        """Compute config hash for manifest."""
        return config_hash(self.to_dict())


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate config from path, returns ExperimentConfig."""
    return ExperimentConfig.from_yaml(path)