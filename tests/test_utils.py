"""JSONL I/O, resume (including a truncated final line), and manifests."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pytest

from qprobe.config import load_config
from qprobe.utils import (
    append_jsonl,
    append_jsonl_many,
    atomic_write_text,
    build_manifest,
    dedupe_jsonl_by_id,
    detect_duplicate_ids,
    read_jsonl,
    resume_index,
    resume_missing,
    run_with_manifest,
    set_seed,
    truncate_to_last_complete_line,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def test_set_seed_is_reproducible():
    set_seed(11)
    first = (random.random(), float(np.random.rand()))
    set_seed(11)
    second = (random.random(), float(np.random.rand()))
    assert first == second


def test_append_and_read_round_trip(tmp_path):
    path = tmp_path / "records.jsonl"
    append_jsonl(path, {"id": "a", "value": 1})
    append_jsonl_many(path, [{"id": "b", "value": 2}, {"id": "c", "value": 3}])
    records = read_jsonl(path)
    assert [r["id"] for r in records] == ["a", "b", "c"]


def test_read_missing_file_returns_empty(tmp_path):
    assert read_jsonl(tmp_path / "nope.jsonl") == []


def test_truncated_final_line_is_dropped(tmp_path):
    path = tmp_path / "truncated.jsonl"
    append_jsonl_many(path, [{"id": "a"}, {"id": "b"}])
    with open(path, "a", encoding="utf-8") as handle:
        handle.write('{"id": "c", "val')  # killed mid-write
    records = read_jsonl(path)
    assert [r["id"] for r in records] == ["a", "b"]


def test_truncate_to_last_complete_line_repairs_in_place(tmp_path):
    path = tmp_path / "truncated.jsonl"
    append_jsonl_many(path, [{"id": "a"}, {"id": "b"}])
    with open(path, "a", encoding="utf-8") as handle:
        handle.write('{"id": "c"')
    removed = truncate_to_last_complete_line(path)
    assert removed > 0
    assert [r["id"] for r in read_jsonl(path)] == ["a", "b"]
    # a well-formed file is left alone
    assert truncate_to_last_complete_line(path) == 0


def test_malformed_middle_line_raises(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text('{"id": "a"}\nnot json\n{"id": "c"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSONL"):
        read_jsonl(path)


def test_resume_missing_and_index(tmp_path):
    path = tmp_path / "resume.jsonl"
    append_jsonl_many(path, [{"id": "a"}, {"id": "c"}])
    assert resume_missing(path, ["a", "b", "c", "d"]) == ["b", "d"]
    assert set(resume_index(path)) == {"a", "c"}


def test_resume_after_simulated_kill_has_no_duplicates_or_gaps(tmp_path):
    """Kill mid-way, restart, and check the ids are exactly the input set."""
    path = tmp_path / "stage.jsonl"
    ids = [f"q{i}" for i in range(25)]
    append_jsonl_many(path, [{"id": i} for i in ids[:10]])
    with open(path, "a", encoding="utf-8") as handle:  # partial write of #11
        handle.write('{"id": "q10", "answ')
    truncate_to_last_complete_line(path)

    pending = resume_missing(path, ids)
    append_jsonl_many(path, [{"id": i} for i in pending])

    records = read_jsonl(path)
    assert [r["id"] for r in records] == ids
    assert detect_duplicate_ids(records) == []
    assert resume_missing(path, ids) == []


def test_dedupe_jsonl_by_id(tmp_path):
    path = tmp_path / "dupes.jsonl"
    append_jsonl_many(path, [{"id": "a", "v": 1}, {"id": "a", "v": 2}, {"id": "b", "v": 3}])
    before, after = dedupe_jsonl_by_id(path)
    assert (before, after) == (3, 2)
    assert read_jsonl(path)[0]["v"] == 1


def test_manifest_fields_and_config_hash(tmp_path):
    cfg = load_config(DEFAULT_CONFIG)
    start = time.time() - 5
    manifest = build_manifest(cfg, stage="unit", start_time=start, extra={"status": "ok"})
    for key in (
        "config_hash",
        "config",
        "git_commit",
        "gpu_names",
        "package_versions",
        "start_time",
        "end_time",
        "wall_clock_seconds",
        "status",
    ):
        assert key in manifest, key
    assert manifest["config_hash"] == cfg.hash()
    assert manifest["wall_clock_seconds"] >= 0


def test_run_with_manifest_writes_file(tmp_path):
    cfg = load_config(DEFAULT_CONFIG)
    cfg = cfg.with_overrides({"output": {"results_dir": str(tmp_path)}})
    with run_with_manifest(cfg, stage="demo", results_dir=tmp_path):
        pass
    path = tmp_path / "manifests" / "demo.json"
    assert path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["stage"] == "demo"
    assert payload["status"] == "ok"


def test_run_with_manifest_records_failure(tmp_path):
    cfg = load_config(DEFAULT_CONFIG)
    with pytest.raises(RuntimeError):
        with run_with_manifest(cfg, stage="boom", results_dir=tmp_path):
            raise RuntimeError("nope")
    payload = json.loads((tmp_path / "manifests" / "boom.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"


def test_atomic_write_text_is_utf8(tmp_path):
    path = tmp_path / "unicode.txt"
    atomic_write_text(path, "café ✓\n")
    assert path.read_text(encoding="utf-8") == "café ✓\n"


def test_json_default_handles_numpy(tmp_path):
    path = tmp_path / "numpy.jsonl"
    append_jsonl(path, {"float": np.float32(1.5), "int": np.int64(3), "arr": np.arange(2)})
    record = read_jsonl(path)[0]
    assert record["float"] == pytest.approx(1.5)
    assert record["int"] == 3
    assert record["arr"] == [0, 1]


def test_no_env_leak_of_pythonhashseed():
    set_seed(3)
    assert os.environ["PYTHONHASHSEED"] == "3"
