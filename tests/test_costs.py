"""Cost tracking across papermill processes: persistence, merge, missing rows."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import qprobe.pipeline as pipeline_mod
from qprobe import costs as costs_mod
from qprobe.paper import build_assets, write_demo_results
from qprobe.pipeline import (
    build_context,
    merge_stage_costs,
    persist_stage_costs,
    run_stage,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = "triviaqa"

# Runs one real `run_stage` call in a separate interpreter, with the stage body
# replaced by a function that records a known measured cost. This mirrors
# papermill's one-process-per-notebook layout.
_RECORD_SNIPPET = r"""
import sys
from qprobe.pipeline import STAGE_FUNCTIONS, build_context, run_stage

results, stage, method, dataset = sys.argv[1:5]
seconds = float(sys.argv[5])
n_questions = int(sys.argv[6])
forward_passes = int(sys.argv[7])
generated_tokens = int(sys.argv[8])
gpu = None if sys.argv[9] == "none" else float(sys.argv[9])

def fake_stage(ctx):
    ctx.tracker.record(
        method,
        dataset,
        n_questions=n_questions,
        forward_passes=forward_passes,
        generated_tokens=generated_tokens,
        seconds=seconds,
        gpu_memory_peak_mb=gpu,
    )
    return {"recorded": method}

STAGE_FUNCTIONS[stage] = fake_stage
ctx = build_context(results_dir=results, datasets=(dataset,))
run_stage(ctx, stage)
"""


def _subprocess_env() -> dict:
    env = os.environ.copy()
    src = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _record_cost_in_subprocess(
    results: Path,
    stage: str,
    method: str,
    *,
    seconds: float,
    n_questions: int,
    forward_passes: int = 0,
    generated_tokens: int = 0,
    gpu: float | str = "none",
    dataset: str = DATASET,
) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            _RECORD_SNIPPET,
            str(results),
            stage,
            method,
            dataset,
            str(seconds),
            str(n_questions),
            str(forward_passes),
            str(generated_tokens),
            str(gpu),
        ],
        cwd=str(REPO_ROOT),
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr


def _rows_by_key(payload: dict) -> dict:
    return {(row["method"], row["dataset"]): row for row in payload["rows"]}


def test_costs_recorded_in_separate_processes_are_merged_by_evaluate(tmp_path):
    results = tmp_path / "results"
    _record_cost_in_subprocess(
        results,
        "generate",
        "greedy_generation",
        seconds=1.25,
        n_questions=10,
        forward_passes=10,
        generated_tokens=40,
    )
    _record_cost_in_subprocess(
        results,
        "sample",
        "semantic_entropy",
        seconds=2.5,
        n_questions=10,
        forward_passes=60,
        generated_tokens=100,
        gpu=512.5,
    )

    assert (results / "manifests" / "costs_generate.json").exists()
    assert (results / "manifests" / "costs_sample.json").exists()

    # Fresh context: nothing in memory, so evaluate must merge the manifests.
    ctx = build_context(results_dir=results, datasets=(DATASET,))
    assert ctx.tracker.is_empty()
    run_stage(ctx, "evaluate")

    payload = json.loads(ctx.path("costs.json").read_text(encoding="utf-8"))
    entries = {(e["method"], e["dataset"]): e for e in payload["entries"]}
    assert set(entries) == {("greedy_generation", DATASET), ("semantic_entropy", DATASET)}
    assert entries[("greedy_generation", DATASET)]["seconds"] == pytest.approx(1.25)
    assert entries[("semantic_entropy", DATASET)]["seconds"] == pytest.approx(2.5)
    assert entries[("semantic_entropy", DATASET)]["gpu_memory_peak_mb"] == pytest.approx(512.5)
    assert entries[("greedy_generation", DATASET)]["gpu_memory_peak_mb"] is None

    rows = _rows_by_key(payload)
    gen = rows[("greedy_generation", DATASET)]
    assert gen["measured"] is True
    assert gen["n_questions"] == 10
    assert gen["forward_passes"] == 10
    assert gen["generated_tokens"] == 40
    assert gen["seconds"] == pytest.approx(1.25)
    assert gen["seconds_per_question"] == pytest.approx(0.125)
    assert gen["forward_passes_per_question"] == pytest.approx(1.0)
    assert gen["generated_tokens_per_question"] == pytest.approx(4.0)

    sem = rows[("semantic_entropy", DATASET)]
    assert sem["seconds_per_question"] == pytest.approx(0.25)
    assert sem["forward_passes_per_question"] == pytest.approx(6.0)
    assert sem["generated_tokens_per_question"] == pytest.approx(10.0)
    assert sem["gpu_memory_peak_mb"] == pytest.approx(512.5)

    # A stage with no record is missing (None), never 0.
    missing = rows[("ptrue", DATASET)]
    assert missing["measured"] is False
    assert missing["n_questions"] is None
    assert missing["seconds"] is None
    assert missing["forward_passes_per_question"] is None
    assert missing["seconds_per_question"] is None
    assert missing["gpu_memory_peak_mb"] is None


def test_rerunning_a_stage_replaces_its_cost_entry(tmp_path):
    results = tmp_path / "results"
    _record_cost_in_subprocess(
        results,
        "generate",
        "greedy_generation",
        seconds=1.0,
        n_questions=10,
        forward_passes=10,
        generated_tokens=20,
    )
    _record_cost_in_subprocess(
        results,
        "generate",
        "greedy_generation",
        seconds=3.0,
        n_questions=5,
        forward_passes=5,
        generated_tokens=10,
    )

    snapshot = json.loads((results / "manifests" / "costs_generate.json").read_text(encoding="utf-8"))
    assert len(snapshot["entries"]) == 1
    assert snapshot["entries"][0]["seconds"] == pytest.approx(3.0)
    assert snapshot["entries"][0]["n_questions"] == 5

    ctx = build_context(results_dir=results, datasets=(DATASET,))
    run_stage(ctx, "evaluate")
    payload = json.loads(ctx.path("costs.json").read_text(encoding="utf-8"))
    assert len(payload["entries"]) == 1
    assert payload["entries"][0]["seconds"] == pytest.approx(3.0)  # replaced, not 1.0 + 3.0
    row = _rows_by_key(payload)[("greedy_generation", DATASET)]
    assert row["seconds_per_question"] == pytest.approx(3.0 / 5)
    assert row["n_questions"] == 5


def test_in_memory_and_persisted_stage_costs_are_not_double_counted(tmp_path, monkeypatch):
    results = tmp_path / "results"
    ctx = build_context(results_dir=results, datasets=(DATASET,))

    def fake_generate(c):
        c.tracker.record(
            "greedy_generation", DATASET, n_questions=4, forward_passes=4, seconds=2.0
        )
        return {}

    monkeypatch.setitem(pipeline_mod.STAGE_FUNCTIONS, "generate", fake_generate)
    run_stage(ctx, "generate")
    assert not ctx.tracker.is_empty()
    assert (results / "manifests" / "costs_generate.json").exists()

    run_stage(ctx, "evaluate")
    payload = json.loads(ctx.path("costs.json").read_text(encoding="utf-8"))
    assert len(payload["entries"]) == 1
    assert payload["entries"][0]["seconds"] == pytest.approx(2.0)  # not 4.0
    row = _rows_by_key(payload)[("greedy_generation", DATASET)]
    assert row["seconds_per_question"] == pytest.approx(0.5)


def test_resumed_stage_with_no_new_work_keeps_its_cost_snapshot(tmp_path):
    results = tmp_path / "results"
    ctx = build_context(results_dir=results, datasets=(DATASET,))
    tracker = costs_mod.CostTracker()
    tracker.record("greedy_generation", DATASET, n_questions=3, forward_passes=3, seconds=6.0)
    path = persist_stage_costs(ctx, "generate", tracker)
    assert json.loads(path.read_text(encoding="utf-8"))["entries"][0]["seconds"] == pytest.approx(6.0)

    # A fully resumed stage has an empty tracker; it must not wipe the snapshot.
    persist_stage_costs(ctx, "generate", costs_mod.CostTracker())
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["entries"][0]["seconds"] == pytest.approx(6.0)


def test_merge_stage_costs_ignores_unreadable_manifests(tmp_path):
    results = tmp_path / "results"
    ctx = build_context(results_dir=results, datasets=(DATASET,))
    manifests = results / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    (manifests / "costs_broken.json").write_text("{not json", encoding="utf-8")
    tracker = costs_mod.CostTracker()
    tracker.record("ptrue", DATASET, n_questions=2, forward_passes=2, seconds=0.5)
    persist_stage_costs(ctx, "verbalized", tracker)

    merged = merge_stage_costs(ctx)
    assert set(merged.summary()) == {"ptrue"}


def test_paper_cost_table_is_built_from_the_merged_costs_file(tmp_path):
    results = tmp_path / "results"
    _record_cost_in_subprocess(
        results,
        "generate",
        "greedy_generation",
        seconds=2.0,
        n_questions=4,
        forward_passes=4,
        generated_tokens=8,
    )
    _record_cost_in_subprocess(
        results,
        "sample",
        "semantic_entropy",
        seconds=1.0,
        n_questions=4,
        forward_passes=24,
        generated_tokens=40,
        gpu=1024.0,
    )
    ctx = build_context(results_dir=results, datasets=(DATASET,))
    run_stage(ctx, "evaluate")  # writes costs.json from the merged manifests

    # The paper build also needs the metric/probe files; borrow them from the
    # demo tree without overwriting the merged costs.json.
    demo = write_demo_results(tmp_path / "demo_results")
    shutil.copytree(demo / "metrics", results / "metrics", dirs_exist_ok=True)
    shutil.copytree(demo / "probes", results / "probes", dirs_exist_ok=True)
    (tmp_path / "README.md").write_text("# readme\n", encoding="utf-8")

    build_assets(
        demo=False,
        results_dir=results,
        repo_root=tmp_path,
        bundle=False,
        compile_paper=False,
    )
    tables_dir = tmp_path / "paper_assets" / "tables"
    tex = (tables_dir / "cost.tex").read_text(encoding="utf-8")
    assert "0.500" in tex  # greedy_generation: 2.0 s / 4 questions
    assert "0.250" in tex  # semantic_entropy: 1.0 s / 4 questions
    assert "1024" in tex  # measured GPU peak
    assert r"P(True) & triviaqa & -- & -- & --" in tex

    with open(tables_dir / "cost.csv", encoding="utf-8", newline="") as handle:
        rows = {(r["method"], r["dataset"]): r for r in csv.DictReader(handle)}
    sem = rows[("semantic_entropy", DATASET)]
    assert float(sem["seconds_per_question"]) == pytest.approx(0.25)
    assert float(sem["gpu_memory_peak_mb"]) == pytest.approx(1024.0)
    gen = rows[("greedy_generation", DATASET)]
    assert gen["gpu_memory_peak_mb"] == ""
    missing = rows[("ptrue", DATASET)]
    assert missing["seconds_per_question"] == ""
    assert missing["n_questions"] == ""


def test_cost_tracker_gpu_peak_uses_the_max_across_chunks():
    tracker = costs_mod.CostTracker()
    tracker.record("tbg_probe", DATASET, n_questions=2, seconds=1.0, gpu_memory_peak_mb=100.0)
    tracker.record("tbg_probe", DATASET, n_questions=2, seconds=1.0, gpu_memory_peak_mb=250.0)
    payload = tracker.to_dict()
    assert payload["entries"][0]["gpu_memory_peak_mb"] == pytest.approx(250.0)
    restored = costs_mod.CostTracker.from_dict(payload)
    assert restored.to_dict() == payload

    other = costs_mod.CostTracker()
    other.record("tbg_probe", DATASET, n_questions=2, seconds=1.0, gpu_memory_peak_mb=180.0)
    tracker.merge(other)
    assert tracker.to_dict()["entries"][0]["gpu_memory_peak_mb"] == pytest.approx(250.0)


def test_gpu_peak_helper_is_none_without_cuda(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert pipeline_mod._gpu_peak_mb() is None


def test_cost_table_rows_mark_missing_methods_and_keep_measured_values():
    tracker = costs_mod.CostTracker()
    tracker.record(
        "greedy_generation",
        DATASET,
        n_questions=4,
        forward_passes=4,
        generated_tokens=8,
        seconds=2.0,
        gpu_memory_peak_mb=64.0,
    )
    rows = costs_mod.cost_table_rows(
        tracker.summary(), methods=costs_mod.RECORDED_METHODS, datasets=(DATASET,)
    )
    by_method = {row["method"]: row for row in rows}
    assert set(by_method) == set(costs_mod.RECORDED_METHODS)
    assert by_method["greedy_generation"]["measured"] is True
    assert by_method["greedy_generation"]["seconds_per_question"] == pytest.approx(0.5)
    assert by_method["greedy_generation"]["gpu_memory_peak_mb"] == pytest.approx(64.0)
    assert by_method["ptrue"]["measured"] is False
    assert by_method["ptrue"]["seconds_per_question"] is None
    assert by_method["ptrue"]["forward_passes_per_question"] is None
