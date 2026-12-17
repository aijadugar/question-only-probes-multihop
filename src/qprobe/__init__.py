"""qprobe -- pre-generation (question-only) probes for multi-hop hallucination detection.

The package exposes its modules lazily. ``import qprobe`` and the light modules
(``config``, ``utils``, ``metrics``, ``data.labels``, ``data.splits``) work with
only numpy + pyyaml installed; torch / transformers / datasets are imported the
first time a heavy module (``generate``, ``hidden``, ``models``, ...) is touched.
"""

from __future__ import annotations

import importlib
import logging
from typing import Any, Dict, Tuple

__version__ = "0.1.0"

logger = logging.getLogger(__name__)

#: Importable submodules (resolved on first attribute access).
_SUBMODULES = frozenset(
    {
        "config",
        "utils",
        "numerics",
        "metrics",
        "data",
        "prompts",
        "models",
        "generate",
        "hidden",
        "sampling",
        "entailment",
        "signals",
        "probes",
        "costs",
        "plots",
        "tables",
        "pipeline",
        "formulas",
        "diagrams",
        "values",
        "cli",
    }
)

#: Public names re-exported lazily: name -> (module, attribute).
_ATTRIBUTES: Dict[str, Tuple[str, str]] = {
    # config
    "ExperimentConfig": ("config", "ExperimentConfig"),
    "load_config": ("config", "load_config"),
    "config_hash": ("config", "config_hash"),
    "ConfigError": ("config", "ConfigError"),
    "REPO_ROOT": ("config", "REPO_ROOT"),
    "default_config_path": ("config", "default_config_path"),
    # utils
    "set_seed": ("utils", "set_seed"),
    "append_jsonl": ("utils", "append_jsonl"),
    "read_jsonl": ("utils", "read_jsonl"),
    "resume_missing": ("utils", "resume_missing"),
    "build_manifest": ("utils", "build_manifest"),
    "run_with_manifest": ("utils", "run_with_manifest"),
    "configure_logging": ("utils", "configure_logging"),
    # metrics
    "auroc": ("metrics", "auroc"),
    "bootstrap_auc_ci": ("metrics", "bootstrap_auc_ci"),
    "compute_metrics": ("metrics", "compute_metrics"),
    "ece": ("metrics", "ece"),
    "brier_score": ("metrics", "brier_score"),
    "platt_scaling": ("metrics", "platt_scaling"),
    "apply_platt": ("metrics", "apply_platt"),
    "aurac": ("metrics", "aurac"),
    "selective_accuracy": ("metrics", "selective_accuracy"),
    # data
    "load_dataset_split": ("data.loaders", "load_dataset_split"),
    "prepare_splits": ("data.splits", "prepare_splits"),
    "Example": ("data.schema", "Example"),
    "compute_correctness": ("data.labels", "compute_correctness"),
    "normalize_answer": ("data.labels", "normalize_answer"),
    # prompts
    "build_closed_book_prompt": ("prompts", "build_closed_book_prompt"),
    "build_verbalized_confidence_prompt": ("prompts", "build_verbalized_confidence_prompt"),
    "build_ptrue_prompt": ("prompts", "build_ptrue_prompt"),
    "parse_verbalized_confidence": ("prompts", "parse_verbalized_confidence"),
    # models
    "load_model_registry": ("models", "load_model_registry"),
    "resolve_model_id": ("models", "resolve_model_id"),
    "select_devices": ("models", "select_devices"),
    "safe_model_load": ("models", "safe_model_load"),
    "render_prompt": ("models", "render_prompt"),
    # generation / hidden
    "greedy_generate": ("generate", "greedy_generate"),
    "GenerationStats": ("generate", "GenerationStats"),
    "extract_hidden_states": ("hidden", "extract_hidden_states"),
    "extract_tbg_only": ("hidden", "extract_tbg_only"),
    "selected_layers": ("hidden", "selected_layers"),
    # sampling / entailment
    "sample_answers": ("sampling", "sample_answers"),
    "NLIScorer": ("entailment", "NLIScorer"),
    "get_scorer": ("entailment", "get_scorer"),
    # probes
    "fit_probe": ("probes", "fit_probe"),
    "ProbeModel": ("probes", "ProbeModel"),
    "transfer_scores": ("probes", "transfer_scores"),
    "sweep_layers": ("probes", "sweep_layers"),
    # costs
    "CostTracker": ("costs", "CostTracker"),
}


def __getattr__(name: str) -> Any:
    """Resolve submodules and public names on first use (PEP 562)."""
    if name in _SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    if name in _ATTRIBUTES:
        module_name, attribute = _ATTRIBUTES[name]
        module = importlib.import_module(f".{module_name}", __name__)
        value = getattr(module, attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_SUBMODULES) | set(_ATTRIBUTES))


__all__ = sorted(_SUBMODULES | set(_ATTRIBUTES))
