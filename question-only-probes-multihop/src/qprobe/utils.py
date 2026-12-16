"""Seeding, JSONL I/O, resume helpers, logging, and manifest for qprobe.

Torch imports are lazy (inside functions) so that this module can be imported
and tested without torch installed.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    import random

    random.seed(seed)
    np_random = __import__("numpy").random
    np_random.seed(seed)
    torch_ran = __import__("torch")
    torch_ran.manual_seed(seed)
    torch_ran.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _import_torch():
    """Lazily import torch; returns (torch, np)."""
    import torch

    return torch, np


def append_jsonl(path: Path | str, record: Dict[str, Any]) -> None:
    """Append a single dict record to a JSONL file, creating if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    """Read all records from a JSONL file."""
    path = Path(path)
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def resume_index(path: Path | str, key_field: str = "id") -> Dict[str, int]:
    """Build a lookup dict from a JSONL file keyed by key_field.

    Returns {key: line_index} for efficient resume tracking.
    """
    path = Path(path)
    if not path.exists():
        return {}
    idx: Dict[str, int] = {}
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if line:
                rec = json.loads(line)
                if key_field in rec:
                    idx[rec[key_field]] = i
    return idx


def resume_missing(path: Path | str, ids: List[str]) -> List[str]:
    """Return ids from `ids` that are NOT yet in the JSONL file at `path`.

    Useful for resuming: know which records still need processing.
    """
    idx = resume_index(path)
    missing = [i for i in ids if i not in idx]
    return missing


def compute_manifest(
    config: Any, gpu_names: List[str], start_time: float, end_time: float
) -> Dict[str, Any]:
    """Create a manifest dict for a completed run.

    config can be an ExperimentConfig dict or a dict good enough for hashing.
    """
    torch, np = _import_torch()

    import transformers

    # Compute config hash from dict
    if hasattr(config, "to_dict"):
        cfg_dict = config.to_dict()
    elif isinstance(config, dict):
        cfg_dict = config
    else:
        cfg_dict = {}

    from qprobe.config import config_hash

    manifest: Dict[str, Any] = {
        "config_hash": config_hash(cfg_dict),
        "config": cfg_dict,
        "gpu_names": gpu_names,
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start_time)),
        "end_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end_time)),
        "wall_clock_seconds": int(end_time - start_time),
        "python_version": __import__("sys").version,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "numpy_version": np.__version__,
    }
    return manifest


def write_manifest(path: Path | str, manifest: Dict[str, Any]) -> None:
    """Write manifest JSON to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def safe_model_load(
    model_id: str, dtype: str = "float16", device: str = "cuda:0"
) -> Any:
    """Attempt to load a model with fallback logic.

    Returns (model, tokenizer) or raises with descriptive message.
    (Torch import is lazy - this is a stub; real loading happens in models.py)
    """

    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    except Exception as e:
        raise RuntimeError(f"Failed to load tokenizer for {model_id}: {e}") from None

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, attn_implementation="sdpa"
        )
        model.to(device)
        return model, tokenizer
    except Exception as e:
        raise RuntimeError(f"Failed to load model {model_id}: {e}") from None