"""Seeding, JSONL I/O, resume helpers, logging, and run manifests.

Everything here imports only the standard library plus numpy, so it is
importable without torch / transformers / datasets.
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Seeding
# --------------------------------------------------------------------------- #


def set_seed(seed: int = 42) -> None:
    """Seed ``random``, numpy and (when installed) torch, CPU and all GPUs."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # torch is optional for most of the package
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover - exercised only without torch
        logger.debug("torch not installed; seeded random + numpy only")
    return None


# --------------------------------------------------------------------------- #
# Filesystem helpers
# --------------------------------------------------------------------------- #


def ensure_dir(path: Path | str) -> Path:
    """Create ``path`` (and parents) and return it as a Path."""
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def atomic_write_text(path: Path | str, text: str) -> None:
    """Write text atomically (temp file + ``os.replace``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path | str, obj: Any) -> None:
    """Write JSON atomically, UTF-8, indented, with a trailing newline."""
    atomic_write_text(
        path,
        json.dumps(sanitize_for_json(obj), indent=2, ensure_ascii=False, default=_json_default)
        + "\n",
    )


def sanitize_for_json(obj: Any) -> Any:
    """Recursively replace non-finite floats with ``None`` and numpy scalars with Python.

    ``json.dumps(float("nan"))`` emits the non-standard literal ``NaN``, so a
    failed signal would land in a results file as invalid JSON that only Python
    can read back. Writing ``null`` keeps every results file valid JSON; readers
    map ``None`` back to ``NaN`` explicitly.
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return sanitize_for_json(float(obj))
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(item) for item in obj.tolist()]
    if isinstance(obj, dict):
        return {key: sanitize_for_json(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(item) for item in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)!r} is not JSON serializable")


# --------------------------------------------------------------------------- #
# JSONL I/O with truncation recovery
# --------------------------------------------------------------------------- #


def append_jsonl(path: Path | str, record: Dict[str, Any]) -> None:
    """Append one record to a JSONL file, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(sanitize_for_json(record), ensure_ascii=False, default=_json_default)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def append_jsonl_many(path: Path | str, records: Iterable[Dict[str, Any]]) -> int:
    """Append several records in one open; returns how many were written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(
                json.dumps(sanitize_for_json(record), ensure_ascii=False, default=_json_default) + "\n"
            )
            count += 1
        handle.flush()
        os.fsync(handle.fileno())
    return count


def read_jsonl(
    path: Path | str,
    *,
    tolerant: bool = True,
) -> List[Dict[str, Any]]:
    """Read a JSONL file.

    A run killed mid-write leaves a truncated final line. With ``tolerant``
    (default) that final line is dropped instead of raising, so a restart can
    resume from the last complete record. Any *non-final* malformed line is
    always an error: silently skipping it would hide data corruption.
    """
    path = Path(path)
    if not path.exists():
        return []

    with open(path, "r", encoding="utf-8") as handle:
        raw_lines = handle.readlines()

    records: List[Dict[str, Any]] = []
    last_nonempty = max((i for i, ln in enumerate(raw_lines) if ln.strip()), default=-1)
    for index, raw in enumerate(raw_lines):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            records.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            is_final = index == last_nonempty and not raw.endswith("\n")
            if tolerant and is_final:
                logger.warning(
                    "Dropping truncated final line %d of %s (%s)", index + 1, path, exc.msg
                )
                break
            raise ValueError(
                f"Malformed JSONL record at {path}:{index + 1}: {exc}. "
                "Only a truncated *final* line is recoverable."
            ) from exc
    return records


def truncate_to_last_complete_line(path: Path | str) -> int:
    """Drop a truncated trailing line in place; return bytes removed."""
    path = Path(path)
    if not path.exists():
        return 0
    with open(path, "rb") as handle:
        data = handle.read()
    if not data:
        return 0
    if data.endswith(b"\n"):
        return 0
    last_newline = data.rfind(b"\n")
    keep = data[: last_newline + 1] if last_newline >= 0 else b""
    with open(path, "wb") as handle:
        handle.write(keep)
    return len(data) - len(keep)


def resume_index(path: Path | str, key_field: str = "id") -> Dict[str, int]:
    """Map ``key_field`` -> line index for every complete record in ``path``."""
    index: Dict[str, int] = {}
    for line_no, record in enumerate(read_jsonl(path)):
        key = record.get(key_field)
        if key is not None:
            index[str(key)] = line_no
    return index


def resume_missing(path: Path | str, ids: Sequence[str], key_field: str = "id") -> List[str]:
    """Return the ``ids`` that are not yet present in the JSONL at ``path``."""
    index = resume_index(path, key_field=key_field)
    return [str(i) for i in ids if str(i) not in index]


def detect_duplicate_ids(records: Iterable[Dict[str, Any]], key_field: str = "id") -> List[str]:
    """Return ids that occur more than once (in first-seen order)."""
    seen: set[str] = set()
    dupes: List[str] = []
    for record in records:
        key = str(record.get(key_field))
        if key in seen and key not in dupes:
            dupes.append(key)
        seen.add(key)
    return dupes


def dedupe_jsonl_by_id(path: Path | str, key_field: str = "id") -> Tuple[int, int]:
    """Rewrite a JSONL keeping the first record per id.

    Returns ``(n_before, n_after)``. Used by the resume tests and by any stage
    that was interrupted after a partial flush.
    """
    path = Path(path)
    records = read_jsonl(path)
    seen: set[str] = set()
    kept: List[Dict[str, Any]] = []
    for record in records:
        key = str(record.get(key_field))
        if key not in seen:
            seen.add(key)
            kept.append(record)
    text = "".join(
        json.dumps(sanitize_for_json(r), ensure_ascii=False, default=_json_default) + "\n"
        for r in kept
    )
    atomic_write_text(path, text)
    return len(records), len(kept)


# --------------------------------------------------------------------------- #
# Environment / manifest
# --------------------------------------------------------------------------- #


def git_commit(short: bool = False) -> str:
    """Current git commit (``"unknown"`` when git or a repo is unavailable)."""
    try:
        cmd = ["git", "rev-parse", "--short" if short else "--verify", "HEAD"]
        if short:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True)
        else:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True)
        return out.stdout.strip()
    except Exception:  # pragma: no cover - depends on the environment
        return "unknown"


def package_versions() -> Dict[str, str]:
    """Versions of the packages a run depends on (missing ones -> "absent")."""
    versions: Dict[str, str] = {"python": sys.version.split()[0]}
    for name in ("numpy", "torch", "transformers", "datasets", "sklearn", "scipy"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except Exception:
            versions[name] = "absent"
    return versions


def gpu_names() -> List[str]:
    """Names of visible CUDA devices (empty list without torch or a GPU)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return []
        return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        return []


def build_manifest(
    config: Any,
    *,
    stage: str,
    start_time: float,
    end_time: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the manifest written at the end of every stage."""
    from qprobe.config import config_hash

    if hasattr(config, "to_dict"):
        config_dict = config.to_dict()
    elif isinstance(config, dict):
        config_dict = config
    else:
        config_dict = {}

    end = time.time() if end_time is None else end_time
    manifest: Dict[str, Any] = {
        "stage": stage,
        "config_hash": config_hash(config_dict),
        "config": config_dict,
        "git_commit": git_commit(),
        "git_commit_short": git_commit(short=True),
        "gpu_names": gpu_names(),
        "package_versions": package_versions(),
        "python_executable": sys.executable,
        "start_time": _fmt_time(start_time),
        "end_time": _fmt_time(end),
        "wall_clock_seconds": round(end - start_time, 3),
    }
    if extra:
        manifest.update(extra)
    return manifest


def _fmt_time(timestamp: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(timestamp))


def write_manifest(path: Path | str, manifest: Dict[str, Any]) -> None:
    """Write a manifest JSON atomically."""
    atomic_write_json(path, manifest)


def run_with_manifest(
    config: Any,
    *,
    stage: str,
    results_dir: Path | str,
    extra: Optional[Dict[str, Any]] = None,
):
    """Context manager: time a stage and write ``<results>/manifests/<stage>.json``.

    Usage::

        with run_with_manifest(cfg, stage="generate", results_dir=cfg.output.results_dir):
            ...
    """

    class _Ctx:
        def __init__(self) -> None:
            self.start = time.time()
            self.manifest: Dict[str, Any] = {}

        def __enter__(self) -> "_Ctx":
            self.start = time.time()
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            self.manifest = build_manifest(
                config,
                stage=stage,
                start_time=self.start,
                end_time=time.time(),
                extra={
                    **(extra or {}),
                    "status": "failed" if exc_type is not None else "ok",
                },
            )
            path = Path(results_dir) / "manifests" / f"{stage}.json"
            write_manifest(path, self.manifest)
            return False

    return _Ctx()


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #


def configure_logging(level: int = logging.INFO, log_file: Optional[Path | str] = None) -> None:
    """Configure root logging once, optionally tee-ing to a file."""
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
