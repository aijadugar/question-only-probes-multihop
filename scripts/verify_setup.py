#!/usr/bin/env python
"""Preflight environment checks (non-zero exit on failure).

    python scripts/verify_setup.py            # local
    python scripts/verify_setup.py --kaggle   # require GPUs, Kaggle layout

Checks: imports, ``import qprobe``, GPUs, an fp16 forward pass on a tiny model,
reachability of every registry model id, reachability of every dataset loader,
free disk space for the results tree and for the Hugging Face cache (checked
separately; override with ``QPROBE_MIN_RESULTS_GB`` / ``QPROBE_MIN_HF_CACHE_GB``),
and the presence + validity of the generated notebooks.

On Kaggle, ``HF_HOME`` defaults to ``/tmp/hf_cache`` unless already set.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if SRC.exists() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

TINY_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"
CHECK_TIMEOUT = 60
DEFAULT_MIN_RESULTS_GB = 20.0
DEFAULT_MIN_HF_CACHE_GB = 20.0
KAGGLE_HF_HOME = "/tmp/hf_cache"
NOTEBOOK_NAMES = [
    "00_kaggle_setup",
    "01_prepare_data",
    "02_generate_and_extract",
    "03_sampling_semantic_entropy",
    "04_verbalized_and_ptrue",
    "05_train_probes",
    "06_evaluate_transfer",
    "07_figures_tables_paper",
]

Results = List[Tuple[str, str, str]]  # (name, PASS/FAIL/WARN, detail)


def _with_timeout(func, timeout: int = CHECK_TIMEOUT, default=None):
    """Run ``func`` with a hard timeout; returns ``default`` on timeout."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(func)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            return default
        except Exception as exc:  # noqa: BLE001 - reported by the caller
            return exc


def check_imports() -> Tuple[str, str]:
    required = ["numpy", "yaml", "sklearn", "scipy", "torch", "transformers", "datasets"]
    missing = []
    for name in required:
        try:
            __import__(name)
        except Exception:
            missing.append(name)
    if missing:
        return "FAIL", f"missing imports: {missing}"
    import torch
    import transformers

    return "PASS", f"torch {torch.__version__}, transformers {transformers.__version__}"


def check_qprobe_import() -> Tuple[str, str]:
    try:
        import qprobe

        return "PASS", f"qprobe {qprobe.__version__} at {Path(qprobe.__file__).parent}"
    except Exception as exc:
        return "FAIL", f"{type(exc).__name__}: {exc}"


def check_gpus(require_gpu: bool) -> Tuple[str, str]:
    import torch

    if not torch.cuda.is_available():
        return ("FAIL" if require_gpu else "WARN"), "no CUDA device visible"
    count = torch.cuda.device_count()
    names = [torch.cuda.get_device_name(i) for i in range(count)]
    status = "PASS" if count >= 2 or not require_gpu else "WARN"
    return status, f"{count} GPU(s): {names}"


def check_fp16_forward() -> Tuple[str, str]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        import transformers

        major = int(str(transformers.__version__).split(".")[0])
        dtype_kwarg = {"dtype": dtype} if major >= 5 else {"torch_dtype": dtype}
        tokenizer = AutoTokenizer.from_pretrained(TINY_MODEL, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            TINY_MODEL, attn_implementation="sdpa", **dtype_kwarg
        ).to(device)
        batch = tokenizer(["Hello"], return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**batch).logits
        finite = bool(torch.isfinite(logits).all())
        return (
            ("PASS" if finite else "FAIL"),
            f"tiny fp16 forward on {device}: finite={finite}",
        )
    except Exception as exc:
        return "FAIL", f"{type(exc).__name__}: {exc}"


def _model_reachable(model_id: str) -> Any:
    from huggingface_hub import model_info

    model_info(model_id, timeout=CHECK_TIMEOUT)
    return True


def check_model_ids() -> Tuple[str, str]:
    from qprobe.models import load_model_registry

    try:
        registry = load_model_registry()
    except Exception as exc:
        return "FAIL", f"cannot read configs/models.yaml: {exc}"
    failures = []
    for key, spec in registry.items():
        model_id = spec["huggingface_id"]
        outcome = _with_timeout(lambda mid=model_id: _model_reachable(mid))
        if outcome is None:
            failures.append(f"{key}: timeout")
        elif isinstance(outcome, Exception):
            failures.append(f"{key}: {type(outcome).__name__}")
    if failures:
        return "FAIL", "unreachable model ids: " + "; ".join(failures)
    return "PASS", f"{len(registry)} registry model ids reachable"


def _dataset_reachable(dataset: str) -> Any:
    from datasets import load_dataset

    from qprobe.data.loaders import HUB_SOURCES, HUB_SPLITS

    errors = []
    for hub_id, config in HUB_SOURCES[dataset]:
        try:
            split = HUB_SPLITS[dataset]["train"]
            stream = (
                load_dataset(hub_id, config, split=split, streaming=True)
                if config is not None
                else load_dataset(hub_id, split=split, streaming=True)
            )
            next(iter(stream))
            return True
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{hub_id}: {type(exc).__name__}")
    raise RuntimeError("; ".join(errors))


def check_datasets() -> Tuple[str, str]:
    from qprobe.data.loaders import LOADERS

    failures = []
    for dataset in LOADERS:
        outcome = _with_timeout(lambda name=dataset: _dataset_reachable(name))
        if outcome is None:
            failures.append(f"{dataset}: timeout")
        elif isinstance(outcome, Exception):
            failures.append(f"{dataset}: {outcome}")
    if failures:
        return "FAIL", "unreachable datasets: " + "; ".join(failures)
    return "PASS", f"{len(LOADERS)} dataset sources reachable"


def _is_kaggle() -> bool:
    return Path("/kaggle").exists() or bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))


def ensure_hf_home_default() -> str | None:
    """On Kaggle default ``HF_HOME`` to ``/tmp/hf_cache`` when it is unset."""
    if not os.environ.get("HF_HOME") and _is_kaggle():
        os.environ["HF_HOME"] = KAGGLE_HF_HOME
    return os.environ.get("HF_HOME")


def hf_cache_dir() -> Path:
    """Directory whose disk holds the Hugging Face cache."""
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"])
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if _is_kaggle():
        return Path(KAGGLE_HF_HOME)
    return Path.home() / ".cache" / "huggingface"


def _min_gb(env_name: str, default: float) -> float:
    raw = os.environ.get(env_name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{env_name} must be a number of GB, got {raw!r}") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{env_name} must be a non-negative finite number, got {raw!r}")
    return value


def _nearest_existing(path: Path) -> Path:
    candidate = Path(path)
    while not candidate.exists() and candidate.parent != candidate:
        candidate = candidate.parent
    return candidate


def _fmt_gb(value: float) -> str:
    return f"{value:.0f}" if float(value).is_integer() else f"{value:g}"


def _check_free_space(target: Path, min_gb: float) -> Tuple[str, str]:
    resolved = _nearest_existing(target)
    free_gb = shutil.disk_usage(resolved).free / 1024**3
    status = "PASS" if free_gb >= min_gb else "FAIL"
    return status, f"{free_gb:.1f} GB free at {resolved} (need {_fmt_gb(min_gb)})"


def check_results_disk() -> Tuple[str, str]:
    """Free space where the results tree is written."""
    min_gb = _min_gb("QPROBE_MIN_RESULTS_GB", DEFAULT_MIN_RESULTS_GB)
    target = Path("/kaggle/working") if Path("/kaggle/working").exists() else ROOT
    return _check_free_space(target, min_gb)


def check_hf_cache_disk() -> Tuple[str, str]:
    """Free space where model/dataset downloads are cached (checked separately)."""
    min_gb = _min_gb("QPROBE_MIN_HF_CACHE_GB", DEFAULT_MIN_HF_CACHE_GB)
    return _check_free_space(hf_cache_dir(), min_gb)


def check_notebooks() -> Tuple[str, str]:
    try:
        import nbformat
    except Exception:
        return "WARN", "nbformat not installed; notebook validation skipped"
    notebook_dir = ROOT / "notebooks"
    problems = []
    for name in NOTEBOOK_NAMES:
        path = notebook_dir / f"{name}.ipynb"
        if not path.exists():
            problems.append(f"{name}: missing")
            continue
        try:
            nbformat.validate(nbformat.read(str(path), as_version=4))
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{name}: invalid ({type(exc).__name__})")
    if problems:
        return "FAIL", "; ".join(problems)
    return "PASS", f"{len(NOTEBOOK_NAMES)} notebooks present and valid"


def run_checks(kaggle: bool) -> Results:
    checks = [
        ("imports", lambda: check_imports()),
        ("qprobe import", lambda: check_qprobe_import()),
        ("GPUs", lambda: check_gpus(require_gpu=kaggle)),
        ("fp16 forward", lambda: check_fp16_forward()),
        ("model ids", lambda: check_model_ids()),
        ("datasets", lambda: check_datasets()),
        ("disk results", lambda: check_results_disk()),
        ("disk hf cache", lambda: check_hf_cache_disk()),
        ("notebooks", lambda: check_notebooks()),
    ]
    results: Results = []
    for name, func in checks:
        try:
            status, detail = func()
        except Exception as exc:  # noqa: BLE001
            status, detail = "FAIL", f"{type(exc).__name__}: {exc}"
        results.append((name, status, detail))
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Preflight environment checks.")
    parser.add_argument("--kaggle", action="store_true", help="Require GPUs (Kaggle run).")
    args = parser.parse_args(argv)

    ensure_hf_home_default()
    results = run_checks(kaggle=args.kaggle)
    width = max(len(name) for name, _, _ in results)
    print(f"{'check':<{width}}  status  detail")
    print("-" * (width + 40))
    for name, status, detail in results:
        print(f"{name:<{width}}  {status:<6}  {detail}")

    failed = [name for name, status, _ in results if status == "FAIL"]
    warned = [name for name, status, _ in results if status == "WARN"]
    print()
    if failed:
        print(f"FAILED checks: {failed}")
        return 1
    if warned:
        print(f"Warnings: {warned}")
    print("All required checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
