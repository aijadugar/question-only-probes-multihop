"""The single code path shared by ``scripts/run_stage.py`` and the notebooks.

Stages: ``prepare -> generate -> sample -> verbalized -> probes -> evaluate ->
figures -> paper``. Each one is idempotent and resumable: it appends to JSONL,
skips ids that are already present, repairs a truncated final line, and writes a
manifest with the config hash, git commit, package versions, GPU names and
timings.

Results layout (all paths under ``cfg.output.results_dir``)::

    data/<dataset>_<split>.jsonl              prepared questions (id, gold aliases, ...)
    raw/generation/<dataset>_<split>.jsonl    greedy answer + per-token stats
    raw/correctness/<dataset>_<split>.jsonl   correct_contain / exact_match / f1
    raw/samples/<dataset>_<split>.jsonl       N sampled answers
    raw/semantic_entropy/<dataset>_<split>    semantic entropy + self-consistency
    raw/verbalized/<dataset>_<split>          verbalized confidence
    raw/ptrue/<dataset>_<split>               P(True)
    features/<dataset>_<split>_{tbg,slt}.npy  hidden-state tensors (float16)
    features/<dataset>_<split>_ids.json       row ids + layer list
    probes/<dataset>.json                     fit metadata + layer curves + coefficients
    metrics/<dataset>.json                    per-method metrics
    costs.json, platt.json
    manifests/<stage>.json
    run_meta.json                             mode / n_samples / model (resume guard)

``run_meta.json`` pins the run that produced a results directory. Resuming a
directory with a different mode (smoke vs full), sample count or model raises
:class:`RunMetaMismatch` instead of silently mixing two experiments.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import costs as cost_mod
from .config import REPO_ROOT, ExperimentConfig, load_config
from .data.labels import (
    compute_correctness,
    cross_split_duplicates,
    label_from_prediction,
    warn_if_imbalanced,
)
from .data.splits import prepare_splits, read_split, write_split
from .metrics import (
    apply_platt,
    compute_metrics,
    platt_scaling,
    reliability_data,
    transfer_gap,
)
from .metrics import (
    auroc as metric_auroc,
)
from .numerics import NonFiniteError
from .probes import (
    ProbeModel,
    choose_layer,
    fit_probe,
    layer_auroc_curve,
)
from .utils import (
    append_jsonl_many,
    atomic_write_json,
    read_jsonl,
    resume_index,
    run_with_manifest,
    truncate_to_last_complete_line,
)

logger = logging.getLogger(__name__)

STAGES = (
    "prepare",
    "generate",
    "sample",
    "verbalized",
    "probes",
    "evaluate",
    "figures",
    "paper",
)

DATASETS = ("triviaqa", "hotpotqa", "twikimultihop", "musique")
SPLITS = ("train", "val", "test")
SMOKE_PER_DATASET = 20
SMOKE_N_SAMPLES = 3
RUN_META_FILENAME = "run_meta.json"


class RunMetaMismatch(RuntimeError):
    """A results directory belongs to a different run than the one requested."""

METHOD_LABELS = {
    "tbg_probe": "TBG probe (question-only)",
    "slt_probe": "SLT probe",
    "mean_logprob": "Mean log-prob",
    "token_entropy": "Token entropy",
    "semantic_entropy": "Semantic entropy",
    "self_consistency": "Self-consistency",
    "verbalized_confidence": "Verbalized confidence",
    "ptrue": "P(True)",
}


# --------------------------------------------------------------------------- #
# Run context
# --------------------------------------------------------------------------- #


@dataclass
class RunContext:
    """Everything a stage needs, resolved once from the repo root."""

    config: ExperimentConfig
    datasets: Tuple[str, ...] = DATASETS
    results_dir: Path = field(default_factory=lambda: REPO_ROOT / "results")
    smoke: bool = False
    dry_run: bool = False
    resume: bool = True
    model_key: Optional[str] = None
    model: Any = None
    tokenizer: Any = None
    device: str = "cpu"
    nli_device: str = "cpu"
    platt: Optional[Dict[str, float]] = None
    tracker: cost_mod.CostTracker = field(default_factory=cost_mod.CostTracker)
    log: List[str] = field(default_factory=list)

    # ---- paths ----------------------------------------------------------- #

    @property
    def model_id(self) -> str:
        key = self.model_key or self.config.models.primary
        from .models import resolve_model_id

        return resolve_model_id(key)

    def path(self, *parts: str) -> Path:
        return self.results_dir.joinpath(*parts)

    def dataset_path(self, dataset: str, split: str) -> Path:
        return self.path("data", f"{dataset}_{split}.jsonl")

    def raw_path(self, kind: str, dataset: str, split: str) -> Path:
        return self.path("raw", kind, f"{dataset}_{split}.jsonl")

    def split_sizes(self, dataset: str) -> Tuple[int, int, int]:
        spec = self.config.datasets[dataset]
        if self.smoke:
            return (SMOKE_PER_DATASET, SMOKE_PER_DATASET, SMOKE_PER_DATASET)
        return (spec.train_size, spec.val_size, spec.test_size)

    def ensure_dirs(self) -> None:
        for sub in (
            "data",
            "raw",
            "features",
            "probes",
            "metrics",
            "manifests",
            "figures",
            "tables",
        ):
            self.path(sub).mkdir(parents=True, exist_ok=True)

    def note(self, message: str) -> None:
        logger.info(message)
        self.log.append(message)


def default_results_dir(cfg: ExperimentConfig, *, smoke: bool) -> Path:
    """``results/`` for a full run, ``results_smoke/`` for a smoke run.

    A smoke run must never write into (or resume from) the full-run tree, so the
    two live in sibling roots even when no ``--results-dir`` is given.
    """
    configured = Path(cfg.output.results_dir)
    if smoke:
        return REPO_ROOT / f"{configured.name}_smoke"
    return REPO_ROOT / configured


def run_meta_for(ctx: RunContext) -> Dict[str, Any]:
    """The identity of a run: mode, sample count and model."""
    return {
        "mode": "smoke" if ctx.smoke else "full",
        "n_samples": SMOKE_N_SAMPLES if ctx.smoke else int(ctx.config.sampling.n_samples),
        "model": ctx.model_id,
    }


def ensure_run_meta(ctx: RunContext) -> Dict[str, Any]:
    """Write ``run_meta.json`` or refuse to resume a mismatched directory.

    A results directory is owned by exactly one (mode, n_samples, model) triple.
    Resuming across a mismatch would silently mix a smoke tree with a full run,
    or two different models, so it raises instead.
    """
    meta = run_meta_for(ctx)
    path = ctx.path(RUN_META_FILENAME)
    if not path.exists():
        atomic_write_json(path, meta)
        return meta

    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        existing = {}
    if not isinstance(existing, dict):
        existing = {}

    diffs = {
        key: (existing.get(key), value)
        for key, value in meta.items()
        if existing.get(key) != value
    }
    if not diffs:
        return existing

    found = ", ".join(
        f"{key}: directory has {stored!r}, requested {wanted!r}"
        for key, (stored, wanted) in diffs.items()
    )
    if ctx.resume:
        raise RunMetaMismatch(
            f"{path} belongs to a different run ({found}). Refusing to resume and "
            "mix the two. Use a separate --results-dir (e.g. results_smoke/ for "
            "--smoke) or pass --no-resume to start over in place."
        )
    atomic_write_json(path, meta)
    return meta


def build_context(
    *,
    config_path: Path | str | None = None,
    config: ExperimentConfig | None = None,
    results_dir: Path | str | None = None,
    datasets: Optional[Sequence[str]] = None,
    model: Optional[str] = None,
    smoke: bool = False,
    dry_run: bool = False,
    resume: bool = True,
) -> RunContext:
    """Resolve config, datasets, results directory and devices."""
    from .models import select_devices

    cfg = config if config is not None else load_config(
        config_path if config_path is not None else REPO_ROOT / "configs" / "default.yaml"
    )
    chosen = tuple(datasets) if datasets else DATASETS
    unknown = [d for d in chosen if d not in DATASETS]
    if unknown:
        raise ValueError(f"Unknown dataset(s) {unknown}; known: {DATASETS}")

    if results_dir is None:
        resolved_results = default_results_dir(cfg, smoke=smoke)
    else:
        resolved_results = Path(results_dir)
    if not resolved_results.is_absolute():
        resolved_results = (REPO_ROOT / resolved_results).resolve()

    devices = select_devices(cfg.device, cfg.fallback_device)
    ctx = RunContext(
        config=cfg,
        datasets=chosen,
        results_dir=resolved_results,
        smoke=smoke,
        dry_run=dry_run,
        resume=resume,
        model_key=model or cfg.models.primary,
        device=devices["llm"],
        nli_device=devices["nli"],
    )
    ctx.ensure_dirs()
    ensure_run_meta(ctx)
    return ctx


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #


def ensure_model(ctx: RunContext) -> bool:
    """Load the LLM once; return False in dry-run mode."""
    if ctx.dry_run:
        return False
    if ctx.model is not None:
        return True
    from .models import safe_model_load

    started = time.time()
    model, tokenizer = safe_model_load(
        ctx.model_id,
        dtype="float16",
        device=ctx.device,
        attn_implementation=ctx.config.generation.attn_implementation,
    )
    ctx.model, ctx.tokenizer = model, tokenizer
    ctx.note(f"Loaded {ctx.model_id} on {ctx.device} in {time.time() - started:.1f}s")
    return True


def retry_float32(ctx: RunContext, exc: NonFiniteError) -> bool:
    """Reload the model in float32 after a non-finite forward pass."""
    logger.error("%s -- reloading in float32", exc)
    from .models import safe_model_load

    model, tokenizer = safe_model_load(
        ctx.model_id,
        dtype="float32",
        device=ctx.device,
        attn_implementation=ctx.config.generation.attn_implementation,
    )
    ctx.model, ctx.tokenizer = model, tokenizer
    return True


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def load_examples(ctx: RunContext, dataset: str, split: str):
    return read_split(ctx.dataset_path(dataset, split))


def records_by_id(path: Path) -> Dict[str, Dict[str, Any]]:
    return {str(record["id"]): record for record in read_jsonl(path) if "id" in record}


def _write_progress(ctx: RunContext, stage: str, payload: Dict[str, Any]) -> None:
    atomic_write_json(ctx.path("manifests", f"{stage}_progress.json"), payload)


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (np.floating,)):
        return _json_safe(float(value))
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


# Stages whose work is timed by ``ctx.tracker``. Each persists its tracker at
# the end so the next notebook process can merge it in the evaluate stage.
COST_STAGES: Tuple[str, ...] = ("generate", "sample", "verbalized", "probes")


def _reset_gpu_peak() -> None:
    """Reset CUDA peak-memory counters for every visible GPU (no-op on CPU)."""
    try:
        import torch

        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(index)
    except Exception:
        return


def _gpu_peak_mb() -> Optional[float]:
    """Measured peak CUDA memory allocated since the last reset, in MiB.

    Returns ``None`` when no CUDA device is available; the cost row then shows
    the GPU peak as missing, never as 0.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        peaks = [torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]
        return float(max(peaks)) / (1024.0 ** 2) if peaks else None
    except Exception:
        return None


def _cost_manifest_path(ctx: RunContext, stage: str) -> Path:
    return ctx.path("manifests", f"costs_{stage}.json")


def persist_stage_costs(ctx: RunContext, stage: str, tracker: cost_mod.CostTracker) -> Path:
    """Atomically write a stage's tracker to ``manifests/costs_<stage>.json``.

    A stage that did no new work (fully resumed) has an empty tracker; its
    existing snapshot is kept so real earlier timings are not wiped.
    """
    path = _cost_manifest_path(ctx, stage)
    if tracker.is_empty() and path.exists():
        return path
    payload = {"stage": stage, **tracker.to_dict()}
    atomic_write_json(path, payload)
    return path


def merge_stage_costs(ctx: RunContext) -> cost_mod.CostTracker:
    """Merge every ``manifests/costs_*.json`` with the in-memory tracker.

    Each stage owns one snapshot file that a re-run overwrites, so the file on
    disk is the latest measurement for that stage. In-memory entries replace the
    matching (method, dataset) keys instead of adding to them, so a stage run in
    the same process is never double counted.
    """
    merged = cost_mod.CostTracker()
    for path in sorted(ctx.path("manifests").glob("costs_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(payload, dict):
            merged.replace(cost_mod.CostTracker.from_dict(payload))
    merged.replace(ctx.tracker)
    return merged


def _safe_metrics(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    probs: Optional[Sequence[float]] = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """compute_metrics, but an undefined metric becomes an explicit error."""
    try:
        result = compute_metrics(scores, labels, probs=probs, n_bootstrap=n_bootstrap, seed=seed)
    except ValueError as exc:
        return {"auroc": None, "error": str(exc), "n": len(list(labels))}
    return {key: _json_safe(value) for key, value in result.items()}


def _scores_from_records(
    ids: Sequence[str],
    records: Dict[str, Dict[str, Any]],
    key: str,
) -> np.ndarray:
    """Score column aligned to ``ids``; missing *or null* entries become NaN.

    Failed signals are stored as JSON ``null`` so the null must come back as NaN
    and be excluded by the metric layer, never turned into a zero.
    """
    values = []
    for example_id in ids:
        raw = records[example_id].get(key) if example_id in records else None
        values.append(float("nan") if raw is None else float(raw))
    return np.asarray(values, dtype=float)


# --------------------------------------------------------------------------- #
# Stage: prepare
# --------------------------------------------------------------------------- #


def stage_prepare(ctx: RunContext) -> Dict[str, Any]:
    """Load datasets, filter, de-duplicate, split, and write split JSONL files."""
    summary: Dict[str, Any] = {"datasets": {}}
    for dataset in ctx.datasets:
        train_size, val_size, test_size = ctx.split_sizes(dataset)
        spec = ctx.config.datasets[dataset]
        if ctx.dry_run:
            existing = [ctx.dataset_path(dataset, split).exists() for split in SPLITS]
            present = dict(zip(SPLITS, existing, strict=True))
            summary["datasets"][dataset] = {"dry_run": True, "splits_present": present}
            ctx.note(f"[dry-run] prepare {dataset}: splits present={present}")
            continue

        result = prepare_splits(
            dataset,
            split="train",
            train_size=train_size,
            val_size=val_size,
            test_size=test_size,
            include_yesno=spec.include_yesno,
            seed=ctx.config.seed,
            out_dir=ctx.path("data"),
        )
        stats = result["stats"].to_dict()
        summary["datasets"][dataset] = stats
        ctx.note(
            f"prepare {dataset}: train={stats['counts']['train']} "
            f"val={stats['counts']['val']} test={stats['counts']['test']} "
            f"(yes/no filtered {stats['yesno_filtered']}, duplicates removed "
            f"{stats['duplicate_questions_removed']}, cross-split removed "
            f"{stats['cross_split_removed_from_test']})"
        )

    summary["cross_dataset_duplicates"] = _remove_cross_dataset_duplicates(ctx, summary)
    atomic_write_json(ctx.path("manifests", "prepare_summary.json"), summary)
    return summary


def _remove_cross_dataset_duplicates(ctx: RunContext, summary: Dict[str, Any]) -> Dict[str, Any]:
    """Drop target-test questions that duplicate a TriviaQA probe-train question.

    The probe is fitted on TriviaQA train/val only, so a target test question that
    appears verbatim in that pool would be memorized rather than transferred to.
    Such rows are removed from the target test split and reported loudly.
    """
    if ctx.dry_run or "triviaqa" not in ctx.datasets:
        return {}
    probe_pool = []
    for split in ("train", "val"):
        path = ctx.dataset_path("triviaqa", split)
        if path.exists():
            probe_pool.extend(read_split(path))
    if not probe_pool:
        return {}

    report: Dict[str, Any] = {}
    for dataset in ctx.datasets:
        if dataset == "triviaqa":
            continue
        test_path = ctx.dataset_path(dataset, "test")
        if not test_path.exists():
            continue
        test_examples = read_split(test_path)
        clashes = cross_split_duplicates(probe_pool, test_examples)
        if not clashes:
            report[dataset] = {"duplicates_removed": 0}
            continue
        banned = {example_id for ids in clashes.values() for example_id in ids}
        kept = [ex for ex in test_examples if ex.id not in banned]
        write_split(test_path, kept)
        removed = len(test_examples) - len(kept)
        report[dataset] = {"duplicates_removed": removed, "questions": sorted(clashes)[:10]}
        logger.warning(
            "EXACT DUPLICATES between the TriviaQA probe pool and %s/test: removed %d of %d "
            "question(s) from the test split",
            dataset,
            removed,
            len(test_examples),
        )
        if dataset in summary.get("datasets", {}):
            summary["datasets"][dataset]["counts"]["test"] = len(kept)
            summary["datasets"][dataset]["cross_dataset_removed_from_test"] = removed
    return report


# --------------------------------------------------------------------------- #
# Stage: generate
# --------------------------------------------------------------------------- #


def _render_prompts(tokenizer, questions: Sequence[str], few_shot: bool = True) -> List[str]:
    from .models import render_prompt
    from .prompts import closed_book_messages

    return [
        render_prompt(tokenizer, closed_book_messages(q, few_shot=few_shot)) for q in questions
    ]


def _generate_one_split(ctx: RunContext, dataset: str, split: str) -> Dict[str, Any]:
    examples = load_examples(ctx, dataset, split)
    out_path = ctx.raw_path("generation", dataset, split)
    corr_path = ctx.raw_path("correctness", dataset, split)
    if ctx.resume:
        truncate_to_last_complete_line(out_path)
        truncate_to_last_complete_line(corr_path)
    done = set(resume_index(out_path)) if ctx.resume else set()
    pending = [ex for ex in examples if ex.id not in done]
    if not pending:
        ctx.note(f"generate {dataset}/{split}: nothing to do ({len(done)} records present)")
        return {"dataset": dataset, "split": split, "n_new": 0, "n_total": len(done)}

    if ctx.dry_run:
        ctx.note(f"[dry-run] generate {dataset}/{split}: would generate {len(pending)} answers")
        return {"dataset": dataset, "split": split, "n_new": 0, "n_total": len(done), "dry_run": True}

    ensure_model(ctx)
    prompts = _render_prompts(ctx.tokenizer, [ex.question for ex in pending])
    _reset_gpu_peak()
    started = time.time()

    def run(max_tokens: int = ctx.config.generation.max_new_tokens):
        from .generate import greedy_generate

        return greedy_generate(
            ctx.model,
            ctx.tokenizer,
            prompts,
            max_new_tokens=max_tokens,
            batch_size=ctx.config.generation.batch_size,
            stop_at_newline=ctx.config.generation.stop_at_newline,
            device=ctx.device,
        )

    try:
        stats = run()
    except NonFiniteError as exc:
        retry_float32(ctx, exc)
        stats = run()
    elapsed = time.time() - started

    generation_records: List[Dict[str, Any]] = []
    correctness_records: List[Dict[str, Any]] = []
    for example, stat in zip(pending, stats, strict=True):
        generation_records.append(
            {
                "id": example.id,
                "dataset": dataset,
                "split": split,
                "answer": stat.text,
                "answer_token_ids": list(stat.token_ids),
                **{k: _json_safe(v) for k, v in stat.to_record().items() if k != "answer"},
            }
        )
        correctness = compute_correctness(stat.text, example.gold_answers)
        correctness_records.append(
            {
                "id": example.id,
                "dataset": dataset,
                "split": split,
                **correctness,
                "label": label_from_prediction(stat.text, example.gold_answers),
            }
        )

    append_jsonl_many(out_path, generation_records)
    append_jsonl_many(corr_path, correctness_records)
    ctx.tracker.record(
        cost_mod.METHOD_GENERATION,
        dataset,
        n_questions=len(pending),
        forward_passes=sum(max(1, stat.n_tokens + (1 if stat.stopped_on_eos else 0)) for stat in stats),
        generated_tokens=sum(stat.n_tokens for stat in stats),
        seconds=elapsed,
        gpu_memory_peak_mb=_gpu_peak_mb(),
    )
    accuracy = (
        float(np.mean([r["label"] == 0 for r in correctness_records]))
        if correctness_records
        else float("nan")
    )
    ctx.note(
        f"generate {dataset}/{split}: {len(pending)} new, accuracy={accuracy:.3f}, "
        f"{len(pending) / max(elapsed, 1e-9):.2f} q/s"
    )
    return {
        "dataset": dataset,
        "split": split,
        "n_new": len(pending),
        "n_total": len(done) + len(pending),
        "accuracy_new": accuracy,
        "seconds": elapsed,
    }


def stage_generate(ctx: RunContext) -> Dict[str, Any]:
    """Greedy answers + correctness labels for every dataset/split."""
    summary = {"runs": []}
    for dataset in ctx.datasets:
        for split in SPLITS:
            if not ctx.dataset_path(dataset, split).exists():
                if ctx.dry_run:
                    continue
                raise FileNotFoundError(
                    f"Missing prepared split {ctx.dataset_path(dataset, split)}; run --stage prepare"
                )
            summary["runs"].append(_generate_one_split(ctx, dataset, split))
    return summary


def review_rows(
    ctx: RunContext, dataset: str, split: str = "test", n: int = 30, seed: int = 42
) -> List[Dict[str, Any]]:
    """Sample 30 (question, gold aliases, prediction, label) rows for manual review."""
    examples = {ex.id: ex for ex in load_examples(ctx, dataset, split)}
    generations = records_by_id(ctx.raw_path("generation", dataset, split))
    correctness = records_by_id(ctx.raw_path("correctness", dataset, split))
    ids = sorted(set(examples) & set(generations) & set(correctness))
    rng = np.random.default_rng(seed)
    picked = [ids[i] for i in rng.choice(len(ids), size=min(n, len(ids)), replace=False)] if ids else []
    rows = []
    for example_id in picked:
        example = examples[example_id]
        rows.append(
            {
                "id": example_id,
                "question": example.question,
                "gold_aliases": example.gold_answers,
                "prediction": generations[example_id].get("answer", ""),
                "correct_contain": correctness[example_id].get("correct_contain"),
                "label": correctness[example_id].get("label"),
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Stage: sample (semantic entropy + self-consistency)
# --------------------------------------------------------------------------- #


def _nli_scorer(ctx: RunContext):
    from .entailment import get_scorer

    return get_scorer(
        ctx.config.entailment.model_name,
        device=ctx.nli_device,
        batch_size=ctx.config.entailment.nli_batch_size,
    )


def _sample_one_split(ctx: RunContext, dataset: str, split: str) -> Dict[str, Any]:
    if ctx.dry_run and not ctx.dataset_path(dataset, split).exists():
        ctx.note(f"[dry-run] sample {dataset}/{split}: no prepared split, skipping")
        return {"dataset": dataset, "split": split, "n": 0, "dry_run": True}
    examples = load_examples(ctx, dataset, split)
    out_path = ctx.raw_path("samples", dataset, split)
    if ctx.resume:
        truncate_to_last_complete_line(out_path)
    done = set(resume_index(out_path)) if ctx.resume else set()
    pending = [ex for ex in examples if ex.id not in done]
    n_samples = SMOKE_N_SAMPLES if ctx.smoke else ctx.config.sampling.n_samples

    if pending and not ctx.dry_run:
        ensure_model(ctx)
        from .models import render_prompt
        from .prompts import closed_book_messages
        from .sampling import sample_answers

        prompts = [render_prompt(ctx.tokenizer, closed_book_messages(ex.question)) for ex in pending]
        _reset_gpu_peak()
        started = time.time()

        sampling_stats: Dict[str, int] = {}

        def run():
            return sample_answers(
                ctx.model,
                ctx.tokenizer,
                prompts,
                n_samples=n_samples,
                temperature=ctx.config.sampling.temperature,
                top_p=ctx.config.sampling.top_p,
                top_k=ctx.config.sampling.top_k,
                max_new_tokens=ctx.config.sampling.max_new_tokens,
                batch_size=max(1, ctx.config.generation.batch_size // 2),
                device=ctx.device,
                seed=ctx.config.seed,
                stats=sampling_stats,
            )

        try:
            sampled = run()
        except NonFiniteError as exc:
            retry_float32(ctx, exc)
            sampled = run()
        elapsed = time.time() - started
        records = [
            {"id": ex.id, "dataset": dataset, "split": split, "samples": list(answers)}
            for ex, answers in zip(pending, sampled, strict=True)
        ]
        append_jsonl_many(out_path, records)
        ctx.tracker.record(
            "semantic_entropy",
            dataset,
            n_questions=len(pending),
            forward_passes=sampling_stats.get("forward_passes", 0),
            generated_tokens=sampling_stats.get("generated_tokens", 0),
            seconds=elapsed,
            gpu_memory_peak_mb=_gpu_peak_mb(),
        )
        ctx.note(f"sample {dataset}/{split}: {len(pending)} new ({n_samples} samples each)")
    elif ctx.dry_run:
        ctx.note(f"[dry-run] sample {dataset}/{split}: would sample {len(pending)} questions")

    # Semantic entropy + self-consistency over whatever is present.
    samples = records_by_id(out_path)
    if not samples:
        return {"dataset": dataset, "split": split, "n": 0}

    generation = records_by_id(ctx.raw_path("generation", dataset, split))
    ordered_ids = [ex.id for ex in examples if ex.id in samples and ex.id in generation]
    questions = [next(ex.question for ex in examples if ex.id == i) for i in ordered_ids]
    sample_lists = [samples[i]["samples"] for i in ordered_ids]
    greedy = [generation[i].get("answer", "") for i in ordered_ids]

    se_path = ctx.raw_path("semantic_entropy", dataset, split)
    if ctx.resume:
        truncate_to_last_complete_line(se_path)
    se_done = set(resume_index(se_path)) if ctx.resume else set()
    se_pending_idx = [i for i, qid in enumerate(ordered_ids) if qid not in se_done]

    if se_pending_idx and not ctx.dry_run:
        from .signals.consistency import compute_self_consistency
        from .signals.semantic_entropy import compute_semantic_entropy

        scorer = _nli_scorer(ctx)
        nli_calls_before = scorer.n_model_calls
        _reset_gpu_peak()
        started = time.time()
        se_records = compute_semantic_entropy(
            [questions[i] for i in se_pending_idx],
            [sample_lists[i] for i in se_pending_idx],
            n_samples=n_samples,
            scorer=scorer,
        )
        sc_records = compute_self_consistency(
            [questions[i] for i in se_pending_idx],
            [sample_lists[i] for i in se_pending_idx],
            [greedy[i] for i in se_pending_idx],
            n_samples=n_samples,
            scorer=scorer,
        )
        combined = []
        for offset, index in enumerate(se_pending_idx):
            combined.append(
                {
                    "id": ordered_ids[index],
                    "dataset": dataset,
                    "split": split,
                    "semantic_entropy": _json_safe(se_records[offset]["semantic_entropy"]),
                    "self_consistency": _json_safe(sc_records[offset]["self_consistency"]),
                    "self_consistency_error": _json_safe(sc_records[offset]["error"]),
                    "failed": bool(se_records[offset]["failed"] or sc_records[offset]["failed"]),
                    "failure_reason": se_records[offset].get("failure_reason")
                    or sc_records[offset].get("failure_reason"),
                    "n_samples": se_records[offset]["n_samples"],
                }
            )
        append_jsonl_many(se_path, combined)
        failures = sum(1 for record in combined if record["failed"])
        ctx.tracker.record(
            "self_consistency",
            dataset,
            n_questions=len(combined),
            forward_passes=max(0, scorer.n_model_calls - nli_calls_before),
            seconds=time.time() - started,
            gpu_memory_peak_mb=_gpu_peak_mb(),
        )
        ctx.note(
            f"semantic entropy {dataset}/{split}: {len(combined)} new, {failures} failed"
        )

    return {"dataset": dataset, "split": split, "n": len(ordered_ids)}


def stage_sample(ctx: RunContext) -> Dict[str, Any]:
    """N samples, discrete semantic entropy and semantic self-consistency (test splits)."""
    runs = [
        _sample_one_split(ctx, dataset, "test")
        for dataset in ctx.datasets
        if ctx.dataset_path(dataset, "test").exists() or ctx.dry_run
    ]
    return {"runs": runs}


# --------------------------------------------------------------------------- #
# Stage: verbalized (+ P(True))
# --------------------------------------------------------------------------- #


def _verbalized_one_split(ctx: RunContext, dataset: str, split: str) -> Dict[str, Any]:
    if ctx.dry_run and not ctx.dataset_path(dataset, split).exists():
        ctx.note(f"[dry-run] verbalized {dataset}/{split}: no prepared split, skipping")
        return {"dataset": dataset, "split": split, "dry_run": True}
    examples = load_examples(ctx, dataset, split)
    generation = records_by_id(ctx.raw_path("generation", dataset, split))
    v_path = ctx.raw_path("verbalized", dataset, split)
    p_path = ctx.raw_path("ptrue", dataset, split)
    if ctx.resume:
        truncate_to_last_complete_line(v_path)
        truncate_to_last_complete_line(p_path)
    v_done = set(resume_index(v_path)) if ctx.resume else set()
    p_done = set(resume_index(p_path)) if ctx.resume else set()
    v_pending = [ex for ex in examples if ex.id not in v_done]
    p_pending = [ex for ex in examples if ex.id in generation and ex.id not in p_done]

    if (v_pending or p_pending) and not ctx.dry_run:
        ensure_model(ctx)
        _reset_gpu_peak()
        started = time.time()
        if v_pending:
            from .signals.verbalized import generate_verbalized_confidence

            records = generate_verbalized_confidence(
                ctx.model,
                ctx.tokenizer,
                [ex.question for ex in v_pending],
                max_new_tokens=48,
                batch_size=max(1, ctx.config.generation.batch_size // 2),
                device=ctx.device,
            )
            append_jsonl_many(
                v_path,
                [
                    {
                        "id": ex.id,
                        "dataset": dataset,
                        "split": split,
                        "confidence": _json_safe(record["confidence"]),
                        "error": _json_safe(record["error"]),
                        "parsed": bool(record["parsed"]),
                    }
                    for ex, record in zip(v_pending, records, strict=True)
                ],
            )
            ctx.tracker.record(
                "verbalized_confidence",
                dataset,
                n_questions=len(v_pending),
                forward_passes=len(v_pending)
                + sum(int(record.get("n_new_tokens", 0)) for record in records),
                generated_tokens=sum(int(record.get("n_new_tokens", 0)) for record in records),
                seconds=time.time() - started,
                gpu_memory_peak_mb=_gpu_peak_mb(),
            )
        if p_pending:
            from .signals.ptrue import compute_ptrue

            _reset_gpu_peak()
            started_p = time.time()
            records = compute_ptrue(
                ctx.model,
                ctx.tokenizer,
                [ex.question for ex in p_pending],
                [generation[ex.id].get("answer", "") for ex in p_pending],
                batch_size=max(1, ctx.config.generation.batch_size // 2),
                device=ctx.device,
            )
            append_jsonl_many(
                p_path,
                [
                    {
                        "id": ex.id,
                        "dataset": dataset,
                        "split": split,
                        "ptrue": _json_safe(record["ptrue"]),
                        "error": _json_safe(record["error"]),
                    }
                    for ex, record in zip(p_pending, records, strict=True)
                ],
            )
            ctx.tracker.record(
                "ptrue",
                dataset,
                n_questions=len(p_pending),
                forward_passes=len(p_pending),
                seconds=time.time() - started_p,
                gpu_memory_peak_mb=_gpu_peak_mb(),
            )
    elif ctx.dry_run:
        ctx.note(
            f"[dry-run] verbalized {dataset}/{split}: {len(v_pending)} confidence, "
            f"{len(p_pending)} P(True) pending"
        )

    ctx.note(
        f"verbalized {dataset}/{split}: confidence={len(v_done) + len(v_pending)}, "
        f"ptrue={len(p_done) + len(p_pending)}"
    )
    return {"dataset": dataset, "split": split}


def stage_verbalized(ctx: RunContext) -> Dict[str, Any]:
    """Verbalized confidence and P(True) on test splits."""
    runs = [
        _verbalized_one_split(ctx, dataset, "test")
        for dataset in ctx.datasets
        if ctx.dataset_path(dataset, "test").exists() or ctx.dry_run
    ]
    return {"runs": runs}


# --------------------------------------------------------------------------- #
# Stage: probes
# --------------------------------------------------------------------------- #


def _features_path(ctx: RunContext, dataset: str, split: str, kind: str) -> Path:
    return ctx.path("features", f"{dataset}_{split}_{kind}.npy")


def _ids_path(ctx: RunContext, dataset: str, split: str) -> Path:
    return ctx.path("features", f"{dataset}_{split}_ids.json")


def extract_features_for_split(ctx: RunContext, dataset: str, split: str) -> Dict[str, Any]:
    """Extract and save TBG (prompt only) and SLT (prompt+answer) features."""
    tbg_path = _features_path(ctx, dataset, split, "tbg")
    slt_path = _features_path(ctx, dataset, split, "slt")
    ids_path = _ids_path(ctx, dataset, split)
    if tbg_path.exists() and slt_path.exists() and ids_path.exists() and ctx.resume:
        with open(ids_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        ctx.note(f"features {dataset}/{split}: already present ({len(payload['ids'])} rows)")
        return payload

    if ctx.dry_run:
        ctx.note(f"[dry-run] features {dataset}/{split}: would extract TBG+SLT")
        return {"dry_run": True, "ids": [], "layers": []}

    ensure_model(ctx)
    from .hidden import extract_hidden_states, extract_tbg_only, save_hidden, selected_layers

    examples = load_examples(ctx, dataset, split)
    generation = records_by_id(ctx.raw_path("generation", dataset, split))
    examples = [ex for ex in examples if ex.id in generation]
    if not examples:
        raise FileNotFoundError(
            f"No generated answers for {dataset}/{split}; run --stage generate first"
        )
    layers = selected_layers(
        int(ctx.model.config.num_hidden_layers),
        layer_grid_step=ctx.config.probes.layer_grid_step,
        grid_min_ratio=ctx.config.probes.grid_min_ratio,
        grid_max_ratio=ctx.config.probes.grid_max_ratio,
        explicit=ctx.config.probes.layers,
    )
    prompts = _render_prompts(ctx.tokenizer, [ex.question for ex in examples])
    answers = [
        generation[ex.id].get("answer_token_ids") or generation[ex.id].get("answer", "")
        for ex in examples
    ]
    # TBG (prompt only) and SLT (prompt+answer) are timed separately so the cost
    # table can attribute one forward pass per question to each probe.
    try:
        _reset_gpu_peak()
        tbg_started = time.time()
        tbg = extract_tbg_only(ctx.model, ctx.tokenizer, prompts, layers, device=ctx.device)
        tbg_seconds = time.time() - tbg_started
        tbg_peak = _gpu_peak_mb()
        _reset_gpu_peak()
        slt_started = time.time()
        full = extract_hidden_states(
            ctx.model, ctx.tokenizer, prompts, answers, layers, device=ctx.device
        )
        slt_seconds = time.time() - slt_started
        slt_peak = _gpu_peak_mb()
        slt = full["slt"]
    except NonFiniteError as exc:
        retry_float32(ctx, exc)
        _reset_gpu_peak()
        tbg_started = time.time()
        tbg = extract_tbg_only(ctx.model, ctx.tokenizer, prompts, layers, device=ctx.device)
        tbg_seconds = time.time() - tbg_started
        tbg_peak = _gpu_peak_mb()
        _reset_gpu_peak()
        slt_started = time.time()
        full = extract_hidden_states(
            ctx.model, ctx.tokenizer, prompts, answers, layers, device=ctx.device
        )
        slt_seconds = time.time() - slt_started
        slt_peak = _gpu_peak_mb()
        slt = full["slt"]

    save_hidden(tbg_path, tbg)
    save_hidden(slt_path, slt)
    payload = {
        "dataset": dataset,
        "split": split,
        "ids": [ex.id for ex in examples],
        "layers": [int(layer) for layer in layers],
        "shape": list(tbg.shape),
        "has_slt": [bool(x) for x in full["has_slt"]],
    }
    atomic_write_json(ids_path, payload)
    ctx.tracker.record(
        cost_mod.METHOD_TBG,
        dataset,
        n_questions=len(examples),
        forward_passes=len(examples),
        seconds=tbg_seconds,
        gpu_memory_peak_mb=tbg_peak,
    )
    ctx.tracker.record(
        cost_mod.METHOD_SLT,
        dataset,
        n_questions=len(examples),
        forward_passes=len(examples),
        generated_tokens=sum(
            len(generation[ex.id].get("answer_token_ids") or []) for ex in examples
        ),
        seconds=slt_seconds,
        gpu_memory_peak_mb=slt_peak,
    )
    ctx.note(
        f"features {dataset}/{split}: {tbg.shape} layers={layers} "
        f"(tbg {tbg_seconds:.1f}s, slt {slt_seconds:.1f}s)"
    )
    return payload


def load_features(ctx: RunContext, dataset: str, split: str, kind: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    array = np.load(_features_path(ctx, dataset, split, kind)).astype(np.float32)
    with open(_ids_path(ctx, dataset, split), "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return array, payload


def _stack_split_features(
    ctx: RunContext, dataset: str, kind: str
) -> Tuple[np.ndarray, np.ndarray, List[int], int]:
    """Stack train rows then val rows; return ``(features, labels, layers, n_train)``."""
    arrays = []
    labels: List[int] = []
    layers: List[int] = []
    for split in ("train", "val"):
        features, payload = load_features(ctx, dataset, split, kind)
        if not layers:
            layers = [int(x) for x in payload["layers"]]
        correctness = records_by_id(ctx.raw_path("correctness", dataset, split))
        keep = [i for i, example_id in enumerate(payload["ids"]) if example_id in correctness]
        arrays.append(features[keep])
        labels.extend(int(correctness[payload["ids"][i]]["label"]) for i in keep)
    n_train = arrays[0].shape[0] if arrays else 0
    stacked = np.concatenate(arrays, axis=0) if arrays else np.empty((0, 0, 0))
    return stacked, np.asarray(labels, dtype=int), layers, n_train


def _probe_train_val(ctx: RunContext, dataset: str, kind: str) -> Dict[str, Any]:
    stacked, labels, layers, n_train = _stack_split_features(ctx, dataset, kind)
    y_train, y_val = labels[:n_train], labels[n_train:]
    curve = layer_auroc_curve(
        {layer: stacked[:, slot, :] for slot, layer in enumerate(layers)},
        y_train,
        y_val,
        c_grid=ctx.config.probes.c_grid,
        l2_regularization=ctx.config.probes.l2_regularization,
        max_iter=ctx.config.probes.max_iter,
        tol=ctx.config.probes.tol,
        seed=ctx.config.seed,
    )
    best_layer = choose_layer(curve)
    slot = layers.index(best_layer)
    probe = fit_probe(
        stacked[:n_train, slot, :],
        y_train,
        stacked[n_train:, slot, :],
        y_val,
        c_grid=ctx.config.probes.c_grid,
        l2_regularization=ctx.config.probes.l2_regularization,
        max_iter=ctx.config.probes.max_iter,
        tol=ctx.config.probes.tol,
        seed=ctx.config.seed,
        layer=best_layer,
    )
    return {"probe": probe, "curve": curve, "layers": layers, "slot": slot, "n_train": n_train}


def probe_to_payload(probe: ProbeModel, curve: MappingLike) -> Dict[str, Any]:
    payload = probe.to_metadata()
    payload["coef"] = [float(x) for x in probe.clf.coef_[0]]
    payload["intercept"] = float(probe.clf.intercept_[0])
    payload["scaler_mean"] = [float(x) for x in probe.scaler.mean_]
    payload["scaler_scale"] = [float(x) for x in probe.scaler.scale_]
    payload["layer_curve"] = {str(layer): float(value) for layer, value in curve.items()}
    return payload


MappingLike = Dict[int, float]


def stage_probes(ctx: RunContext) -> Dict[str, Any]:
    """Extract features for all splits, fit per-dataset and TriviaQA-transfer probes.

    A failure to fit the TriviaQA TBG or SLT probe is fatal in a full run: that
    probe is the paper's transfer probe, so silently skipping it would produce a
    misleading results tree. Smoke runs and non-TriviaQA in-domain reference
    probes may legitimately lack both classes and are recorded as skipped
    instead. Either way the error is written to ``probes/<dataset>.json``.
    """
    summary: Dict[str, Any] = {"datasets": {}}
    for dataset in ctx.datasets:
        if ctx.dry_run:
            ctx.note(f"[dry-run] probes {dataset}: would extract features and fit TBG/SLT probes")
            summary["datasets"][dataset] = {"dry_run": True}
            continue
        for split in SPLITS:
            if ctx.dataset_path(dataset, split).exists():
                extract_features_for_split(ctx, dataset, split)
        results: Dict[str, Any] = {"dataset": dataset}
        failures: List[str] = []
        for kind in ("tbg", "slt"):
            try:
                fitted = _probe_train_val(ctx, dataset, kind)
                results[kind] = probe_to_payload(fitted["probe"], fitted["curve"])
            except ValueError as exc:
                results[f"{kind}_error"] = str(exc)
                ctx.note(f"probes {dataset}: {kind.upper()} probe skipped ({exc})")
                if dataset == "triviaqa" and not ctx.smoke:
                    failures.append(f"{kind.upper()} probe failed on triviaqa: {exc}")
        # Persist the payload (including *_error) before failing hard.
        atomic_write_json(ctx.path("probes", f"{dataset}.json"), results)
        summary["datasets"][dataset] = results
        if failures:
            raise RuntimeError("; ".join(failures))
        ctx.note(
            f"probes {dataset}: TBG layer={results.get('tbg', {}).get('layer')} "
            f"val AUROC={results.get('tbg', {}).get('val_auroc')}"
        )
    return summary


# --------------------------------------------------------------------------- #
# Probe application
# --------------------------------------------------------------------------- #


def score_from_payload(payload: Dict[str, Any], features: np.ndarray) -> np.ndarray:
    """P(wrong) from saved coefficients -- exact numpy re-scoring, no sklearn needed."""
    mean = np.asarray(payload["scaler_mean"], dtype=np.float64)
    scale = np.asarray(payload["scaler_scale"], dtype=np.float64)
    coef = np.asarray(payload["coef"], dtype=np.float64)
    intercept = float(payload["intercept"])
    z = (np.asarray(features, dtype=np.float64) - mean) / scale
    logits = z @ coef + intercept
    return 1.0 / (1.0 + np.exp(-logits))


def probe_from_payload(payload: Dict[str, Any]) -> "object":
    """Rebuild a lightweight probe with ``predict_proba`` from saved coefficients.

    Kept for callers that want an object rather than arrays; the pipeline itself
    uses :func:`score_from_payload`.
    """

    class _FrozenProbe:
        def __init__(self, saved: Dict[str, Any]) -> None:
            self.saved = saved
            self.layer = saved.get("layer")
            self.C = saved.get("C")
            self.val_auroc = saved.get("val_auroc", float("nan"))

        def predict_proba(self, features: np.ndarray) -> np.ndarray:
            return score_from_payload(self.saved, features)

    return _FrozenProbe(payload)


def _read_probe(ctx: RunContext, dataset: str, kind: str) -> Optional[Dict[str, Any]]:
    path = ctx.path("probes", f"{dataset}.json")
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload.get(kind)


def _apply_probe_to_split(
    ctx: RunContext, probe_payload: Dict[str, Any], dataset: str, split: str, kind: str
) -> Tuple[List[str], np.ndarray]:
    features, ids_payload = load_features(ctx, dataset, split, kind)
    layers = [int(x) for x in ids_payload["layers"]]
    layer = int(probe_payload["layer"])
    if layer not in layers:
        raise ValueError(f"Probe layer {layer} not in extracted layers {layers} for {dataset}/{split}")
    slot = layers.index(layer)
    scores = score_from_payload(probe_payload, features[:, slot, :])
    return list(ids_payload["ids"]), scores


# --------------------------------------------------------------------------- #
# Stage: evaluate
# --------------------------------------------------------------------------- #


def _labels_for_split(ctx: RunContext, dataset: str, split: str, ids: Sequence[str]) -> np.ndarray:
    correctness = records_by_id(ctx.raw_path("correctness", dataset, split))
    labels = []
    for example_id in ids:
        record = correctness.get(example_id)
        label = record.get("label") if record else None
        labels.append(int(label) if label is not None else -1)
    return np.asarray(labels, dtype=int)


def _gather_scores(ctx: RunContext, dataset: str) -> Dict[str, Any]:
    """All method scores on the test split, aligned to one id order."""
    split = "test"
    examples = load_examples(ctx, dataset, split)
    order = [ex.id for ex in examples]
    generation = records_by_id(ctx.raw_path("generation", dataset, split))

    scores: Dict[str, np.ndarray] = {}
    methods_present: List[str] = []

    def add(method: str, values: np.ndarray) -> None:
        scores[method] = np.asarray(values, dtype=float)
        methods_present.append(method)

    def aligned(path_kind: str, key: str) -> np.ndarray:
        records = records_by_id(ctx.raw_path(path_kind, dataset, split))
        return _scores_from_records(order, records, key)

    mean_logprobs = np.asarray(
        [generation.get(i, {}).get("mean_logprob", np.nan) for i in order], dtype=float
    )
    entropies = np.asarray(
        [generation.get(i, {}).get("mean_token_entropy", np.nan) for i in order], dtype=float
    )
    add("mean_logprob", -mean_logprobs)
    add("token_entropy", entropies)
    add("semantic_entropy", aligned("semantic_entropy", "semantic_entropy"))
    add("self_consistency", aligned("semantic_entropy", "self_consistency_error"))
    add("verbalized_confidence", aligned("verbalized", "error"))
    add("ptrue", aligned("ptrue", "error"))

    transfer = _read_probe(ctx, "triviaqa", "tbg")
    if transfer is not None:
        ids, tbg_scores = _apply_probe_to_split(ctx, transfer, dataset, split, "tbg")
        lookup = dict(zip(ids, tbg_scores, strict=True))
        add("tbg_probe", np.asarray([lookup.get(i, np.nan) for i in order], dtype=float))

    slt_transfer = _read_probe(ctx, "triviaqa", "slt")
    if slt_transfer is not None:
        ids, slt_scores = _apply_probe_to_split(ctx, slt_transfer, dataset, split, "slt")
        lookup = dict(zip(ids, slt_scores, strict=True))
        add("slt_probe", np.asarray([lookup.get(i, np.nan) for i in order], dtype=float))

    labels = _labels_for_split(ctx, dataset, split, order)
    keep = labels >= 0
    order = [i for i, k in zip(order, keep, strict=True) if k]
    labels = labels[keep]
    for method in list(scores):
        scores[method] = scores[method][keep]

    return {"order": order, "labels": labels, "scores": scores, "methods": methods_present}


def _fit_platt_on_triviaqa_val(ctx: RunContext) -> Optional[Dict[str, Any]]:
    transfer = _read_probe(ctx, "triviaqa", "tbg")
    if transfer is None:
        return None
    ids, scores = _apply_probe_to_split(ctx, transfer, "triviaqa", "val", "tbg")
    labels = _labels_for_split(ctx, "triviaqa", "val", ids)
    keep = labels >= 0
    scores, labels = scores[keep], labels[keep]
    try:
        a, b = platt_scaling(scores, labels)
    except ValueError as exc:
        ctx.note(f"Platt scaling skipped: {exc}")
        return None
    payload = {"a": float(a), "b": float(b), "n_val": int(labels.size)}
    atomic_write_json(ctx.path("platt.json"), payload)
    ctx.note(f"Platt scaling fitted on TriviaQA val: a={a:.4f} b={b:.4f} (n={labels.size})")
    return payload


def stage_evaluate(ctx: RunContext) -> Dict[str, Any]:
    """Per-method metrics on each test split; Platt on TriviaQA val; costs."""
    summary: Dict[str, Any] = {"datasets": {}}
    if ctx.dry_run:
        ctx.note("[dry-run] evaluate: would compute metrics for each dataset")
        return summary

    platt = _fit_platt_on_triviaqa_val(ctx)
    ctx.platt = platt

    for dataset in ctx.datasets:
        if not ctx.raw_path("generation", dataset, "test").exists():
            ctx.note(f"evaluate {dataset}: no test generations, skipping")
            continue
        gathered = _gather_scores(ctx, dataset)
        labels = gathered["labels"]
        if labels.size:
            warn_if_imbalanced(labels, split_name=f"{dataset}/test")

        metrics: Dict[str, Any] = {}
        failure_counts: Dict[str, int] = {}
        probs_for_calibration: Dict[str, np.ndarray] = {}
        if platt is not None:
            for method in ("tbg_probe", "slt_probe"):
                if method in gathered["scores"]:
                    probs_for_calibration[method] = apply_platt(
                        gathered["scores"][method], platt["a"], platt["b"]
                    )
        for method in gathered["methods"]:
            values = gathered["scores"][method]
            failure_counts[method] = int(np.sum(~np.isfinite(values)))
            metrics[method] = _safe_metrics(
                values,
                labels,
                probs=probs_for_calibration.get(method),
                n_bootstrap=200 if ctx.smoke else 1000,
                seed=ctx.config.seed,
            )
            if method in probs_for_calibration:
                metrics[method]["calibration"] = "platt(triviaqa_val)"

        # by hop count (MuSiQue)
        by_hops: Dict[str, Dict[int, float]] = {}
        examples = {ex.id: ex for ex in load_examples(ctx, dataset, "test")}
        hop_values = np.asarray(
            [
                examples[i].hops
                if examples.get(i) is not None and examples[i].hops is not None
                else -1
                for i in gathered["order"]
            ]
        )
        for hop in sorted(set(hop_values.tolist())):
            if hop < 0:
                continue
            mask = hop_values == hop
            if mask.sum() < 5 or np.unique(labels[mask]).size < 2:
                continue
            for method in gathered["methods"]:
                try:
                    by_hops.setdefault(method, {})[int(hop)] = float(
                        metric_auroc(gathered["scores"][method][mask], labels[mask])
                    )
                except ValueError:
                    continue

        # in-domain reference and transfer gap
        gaps: List[Dict[str, Any]] = []
        in_domain = _read_probe(ctx, dataset, "tbg")
        if in_domain is not None and "tbg_probe" in gathered["scores"]:
            ids, domain_scores = _apply_probe_to_split(ctx, in_domain, dataset, "test", "tbg")
            lookup = dict(zip(ids, domain_scores, strict=True))
            aligned = np.asarray([lookup.get(i, np.nan) for i in gathered["order"]], dtype=float)
            try:
                in_domain_auroc = float(metric_auroc(aligned, labels))
                transfer_auroc = float(metric_auroc(gathered["scores"]["tbg_probe"], labels))
                gaps.append(
                    {
                        "dataset": dataset,
                        "in_domain_auroc": in_domain_auroc,
                        "transfer_auroc": transfer_auroc,
                        "gap": transfer_gap(in_domain_auroc, transfer_auroc),
                    }
                )
            except ValueError as exc:
                ctx.note(f"evaluate {dataset}: transfer gap skipped ({exc})")

        accuracy = float(np.mean(labels == 0)) if labels.size else float("nan")
        payload = {
            "dataset": dataset,
            "split": "test",
            "n_questions": int(labels.size),
            "n_wrong": int(labels.sum()),
            "accuracy": accuracy,
            "methods": metrics,
            "failure_counts": failure_counts,
            "transfer_gaps": gaps,
            "auroc_by_hops": by_hops,
        }
        atomic_write_json(ctx.path("metrics", f"{dataset}.json"), payload)
        summary["datasets"][dataset] = payload

        # Reliability data for the calibrated TBG probe.
        if "tbg_probe" in probs_for_calibration:
            atomic_write_json(
                ctx.path("metrics", f"{dataset}_reliability.json"),
                reliability_data(probs_for_calibration["tbg_probe"], labels),
            )
        ctx.note(
            f"evaluate {dataset}: n={labels.size} accuracy={accuracy:.3f} "
            f"TBG AUROC={metrics.get('tbg_probe', {}).get('auroc')}"
        )

    # Costs: merge every stage's persisted snapshot (manifest/costs_<stage>.json)
    # with any in-memory entries, so costs survive papermill's per-notebook
    # processes. Missing stages keep rows with None ("--"), never 0.
    merged = merge_stage_costs(ctx)
    merged_summary = merged.summary()
    row_datasets = list(ctx.datasets)
    for per_method in merged_summary.values():
        for recorded_dataset in per_method:
            if recorded_dataset not in row_datasets:
                row_datasets.append(recorded_dataset)
    rows = cost_mod.cost_table_rows(
        merged_summary,
        methods=cost_mod.RECORDED_METHODS,
        datasets=row_datasets,
    )
    atomic_write_json(ctx.path("costs.json"), {**merged.to_dict(), "rows": rows})
    return summary


# --------------------------------------------------------------------------- #
# Stage: figures
# --------------------------------------------------------------------------- #


def _load_metric_payloads(ctx: RunContext) -> Dict[str, Dict[str, Any]]:
    payloads: Dict[str, Dict[str, Any]] = {}
    for dataset in ctx.datasets:
        path = ctx.path("metrics", f"{dataset}.json")
        if path.exists():
            with open(path, "r", encoding="utf-8") as handle:
                payloads[dataset] = json.load(handle)
    return payloads


def stage_figures(ctx: RunContext) -> Dict[str, Any]:
    """All paper figures from results files."""
    if ctx.dry_run:
        ctx.note("[dry-run] figures: would render 8 figures from metrics/*.json")
        return {"dry_run": True}

    from . import plots

    payloads = _load_metric_payloads(ctx)
    if not payloads:
        raise FileNotFoundError(
            f"No metrics under {ctx.path('metrics')}; run --stage evaluate first"
        )
    figures_dir = ctx.path("figures")

    methods = [m for m in METHOD_LABELS if any(m in p["methods"] for p in payloads.values())]

    auroc_bars = {
        dataset: {
            method: {
                "auroc": record.get("auroc"),
                "ci_lower": record.get("ci_lower"),
                "ci_upper": record.get("ci_upper"),
            }
            for method, record in payload["methods"].items()
            if record.get("auroc") is not None
        }
        for dataset, payload in payloads.items()
    }
    auroc_bars = {d: m for d, m in auroc_bars.items() if m}
    if auroc_bars:
        plots.plot_auroc_bars(auroc_bars, figures_dir / "auroc_bars", methods=methods)

    curves: Dict[str, Dict[str, Dict[int, float]]] = {}
    for dataset in ctx.datasets:
        probe_path = ctx.path("probes", f"{dataset}.json")
        if not probe_path.exists():
            continue
        with open(probe_path, "r", encoding="utf-8") as handle:
            probe_payload = json.load(handle)
        curves[dataset] = {}
        for kind, method in (("tbg", "tbg_probe"), ("slt", "slt_probe")):
            record = probe_payload.get(kind)
            if record and record.get("layer_curve"):
                curves[dataset][method] = {
                    int(layer): float(value) for layer, value in record["layer_curve"].items()
                }
    curves = {d: c for d, c in curves.items() if c}
    if curves:
        plots.plot_auroc_by_layer(curves, figures_dir / "auroc_by_layer")

    gap_rows = [gap for payload in payloads.values() for gap in payload.get("transfer_gaps", [])]
    if gap_rows:
        plots.plot_transfer_gap(gap_rows, figures_dir / "transfer_gap")

    hops = {
        dataset: payload["auroc_by_hops"]
        for dataset, payload in payloads.items()
        if payload.get("auroc_by_hops")
    }
    if hops:
        # use the dataset that has hop breakdowns (MuSiQue)
        plots.plot_hops_auroc(hops[sorted(hops)[0]], figures_dir / "auroc_by_hops")

    selective: Dict[str, Dict[str, Dict[float, float]]] = {}
    for dataset, payload in payloads.items():
        per_method: Dict[str, Dict[float, float]] = {}
        for method, record in payload["methods"].items():
            curve = {
                float(key.split("@")[1]): value
                for key, value in record.items()
                if key.startswith("selective_accuracy@") and value is not None
            }
            if curve:
                per_method[method] = curve
        if per_method:
            selective[dataset] = per_method
    if selective:
        plots.plot_selective_accuracy(selective, figures_dir / "selective_accuracy", methods=methods)

    cost_rows = []
    costs_path = ctx.path("costs.json")
    if costs_path.exists():
        with open(costs_path, "r", encoding="utf-8") as handle:
            cost_payload = json.load(handle)
        for row in cost_payload.get("rows", []):
            dataset = row["dataset"]
            method = row["method"]
            auroc_value = payloads.get(dataset, {}).get("methods", {}).get(method, {}).get("auroc")
            seconds = row.get("seconds_per_question")
            if auroc_value is None or seconds is None or not np.isfinite(seconds):
                continue
            cost_rows.append(
                {
                    "method": method,
                    "dataset": dataset,
                    "seconds_per_question": seconds,
                    "auroc": auroc_value,
                }
            )
    if cost_rows:
        plots.plot_cost_vs_auroc(cost_rows, figures_dir / "cost_vs_auroc")

    reliability = {}
    for dataset in ctx.datasets:
        path = ctx.path("metrics", f"{dataset}_reliability.json")
        if path.exists():
            with open(path, "r", encoding="utf-8") as handle:
                reliability[dataset] = json.load(handle)
    if reliability:
        plots.plot_reliability(reliability, figures_dir / "reliability")

    accuracy = {d: p["accuracy"] for d, p in payloads.items() if p.get("accuracy") is not None}
    if accuracy:
        plots.plot_dataset_accuracy(
            accuracy,
            {d: p["n_questions"] for d, p in payloads.items()},
            figures_dir / "accuracy_by_dataset",
        )

    ctx.note(f"figures: wrote {len(list(figures_dir.glob('*.png')))} PNG + PDF figures")
    return {"figures": sorted(path.name for path in figures_dir.glob("*.png"))}


# --------------------------------------------------------------------------- #
# Stage: paper
# --------------------------------------------------------------------------- #


def stage_paper(ctx: RunContext) -> Dict[str, Any]:
    """Formulas, diagrams, tables, values, README block and the Overleaf bundle."""
    if ctx.dry_run:
        ctx.note("[dry-run] paper: would build formulas/diagrams/tables/values")
        return {"dry_run": True}

    from .paper import build_assets

    outputs = build_assets(
        results_dir=ctx.results_dir,
        datasets=ctx.datasets,
        demo=False,
        repo_root=REPO_ROOT,
    )
    return {key: str(value) for key, value in outputs.items()}


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


STAGE_FUNCTIONS = {
    "prepare": stage_prepare,
    "generate": stage_generate,
    "sample": stage_sample,
    "verbalized": stage_verbalized,
    "probes": stage_probes,
    "evaluate": stage_evaluate,
    "figures": stage_figures,
    "paper": stage_paper,
}


def run_stage(ctx: RunContext, stage: str) -> Dict[str, Any]:
    """Run one stage under its manifest."""
    if stage not in STAGE_FUNCTIONS:
        raise ValueError(f"Unknown stage {stage!r}; known: {sorted(STAGE_FUNCTIONS)}")
    started = time.time()
    with run_with_manifest(
        ctx.config,
        stage=stage,
        results_dir=ctx.results_dir,
        extra={
            "smoke": ctx.smoke,
            "dry_run": ctx.dry_run,
            "datasets": list(ctx.datasets),
            "model_id": None if ctx.dry_run else ctx.model_id,
            "device": ctx.device,
            "nli_device": ctx.nli_device,
        },
    ):
        if stage in COST_STAGES:
            # Give every stage a fresh tracker so the snapshot written to
            # manifests/costs_<stage>.json contains only that stage's timings.
            stage_tracker = cost_mod.CostTracker()
            previous_tracker = ctx.tracker
            ctx.tracker = stage_tracker
            try:
                result = STAGE_FUNCTIONS[stage](ctx)
            finally:
                ctx.tracker = previous_tracker
            previous_tracker.replace(stage_tracker)
            persist_stage_costs(ctx, stage, stage_tracker)
        else:
            result = STAGE_FUNCTIONS[stage](ctx)
    elapsed = time.time() - started
    ctx.note(f"stage {stage} finished in {elapsed:.1f}s")
    return {"stage": stage, "seconds": elapsed, "result": result}


def run_all(
    ctx: RunContext,
    *,
    stages: Sequence[str] = STAGES,
) -> List[Dict[str, Any]]:
    """Run stages in order."""
    return [run_stage(ctx, stage) for stage in stages]


def project_full_runtime(
    ctx: RunContext, measured: Dict[str, float]
) -> Dict[str, Any]:
    """Project the full run from measured questions/second (smoke mode).

    ``measured`` maps a stage/scope key to questions per second. The projection
    uses the configured (non-smoke) split sizes.
    """
    config_sizes = {
        dataset: (
            ctx.config.datasets[dataset].train_size
            + ctx.config.datasets[dataset].val_size
            + ctx.config.datasets[dataset].test_size
        )
        for dataset in ctx.datasets
    }
    total_questions = sum(config_sizes.values())
    projections: Dict[str, Any] = {"questions_per_dataset": config_sizes}
    for key, throughput in measured.items():
        if throughput and np.isfinite(throughput) and throughput > 0:
            projections[key] = {
                "questions_per_second": throughput,
                "projected_hours": (total_questions / throughput) / 3600.0,
            }
    return projections
