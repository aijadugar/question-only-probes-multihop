"""Command-line interface: ``python scripts/run_stage.py ...`` / ``qprobe ...``.

Examples
--------
    python scripts/run_stage.py --smoke --dry-run
    python scripts/run_stage.py --smoke
    python scripts/run_stage.py --stage generate --model qwen25_3b
    python scripts/run_stage.py --all --datasets triviaqa hotpotqa
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

from .pipeline import (
    DATASETS,
    SMOKE_N_SAMPLES,
    SMOKE_PER_DATASET,
    STAGES,
    RunContext,
    RunMetaMismatch,
    build_context,
    project_full_runtime,
    review_rows,
    run_all,
)
from .utils import configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qprobe",
        description="Question-only (TBG) probes for multi-hop hallucination detection.",
    )
    parser.add_argument(
        "--stage",
        choices=list(STAGES) + ["all"],
        help="Stage to run. Omit with --smoke to run every stage.",
    )
    parser.add_argument(
        "--all", action="store_true", help="Run every stage in order (alias for --stage all)."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=f"Smoke run: {SMOKE_PER_DATASET} questions/dataset, N={SMOKE_N_SAMPLES} samples.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exercise wiring and validate paths without loading models or downloading data.",
    )
    parser.add_argument("--model", default=None, help="Registry key or Hugging Face model id.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        choices=list(DATASETS),
        help="Datasets to run (default: all four).",
    )
    parser.add_argument(
        "--config", default=None, help="Path to a YAML config (default: configs/default.yaml)."
    )
    parser.add_argument("--results-dir", default=None, help="Output directory (default: results/).")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing JSONL (default: on).",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level (default INFO).")
    return parser


def _count_questions(result: Dict[str, Any], stage: str) -> Optional[int]:
    payload = result.get("result", {})
    if stage == "generate":
        runs = payload.get("runs", [])
        return sum(int(run.get("n_new", 0)) for run in runs)
    if stage in ("sample", "verbalized"):
        runs = payload.get("runs", [])
        return sum(int(run.get("n", 0)) for run in runs)
    return None


def _print_stage_throughput(results: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Print q/s per stage and return the measurable throughputs."""
    throughputs: Dict[str, float] = {}
    print("\nStage throughput")
    print(f"{'stage':<14}{'seconds':>10}{'questions':>12}{'q/sec':>10}")
    for record in results:
        stage = record["stage"]
        seconds = float(record.get("seconds", 0.0))
        count = _count_questions(record, stage)
        if count is not None and count > 0 and seconds > 0:
            rate = count / seconds
            throughputs[stage] = rate
            print(f"{stage:<14}{seconds:>10.1f}{count:>12}{rate:>10.2f}")
        else:
            print(f"{stage:<14}{seconds:>10.1f}{'-':>12}{'-':>10}")
    return throughputs


def _print_accuracy(ctx: RunContext) -> None:
    print("\nAccuracy (greedy answer, contain match)")
    for dataset in ctx.datasets:
        path = ctx.path("metrics", f"{dataset}.json")
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        print(
            f"  {dataset:<16} n={payload.get('n_questions', 0):>5} "
            f"accuracy={payload.get('accuracy', float('nan')):.3f}"
        )


def _print_review_rows(ctx: RunContext, n: int = 30) -> None:
    print(f"\nManual label review: {n} random rows per dataset (test split)")
    for dataset in ctx.datasets:
        try:
            rows = review_rows(ctx, dataset, "test", n=n)
        except FileNotFoundError:
            continue
        if not rows:
            continue
        print(f"\n--- {dataset} ({len(rows)} rows) ---")
        for row in rows:
            gold = "; ".join(row["gold_aliases"][:3])
            print(
                f"[{row['label']}] Q: {row['question'][:90]}\n"
                f"      gold: {gold[:80]}\n"
                f"      pred: {str(row['prediction'])[:80]}"
            )


def _print_projection(ctx: RunContext, throughputs: Dict[str, float]) -> None:
    if not throughputs:
        return
    projection = project_full_runtime(ctx, throughputs)
    print("\nProjected full-run time (from measured throughput)")
    for key, payload in projection.items():
        if key == "questions_per_dataset":
            print(f"  configured questions: {sum(payload.values())}")
            continue
        print(
            f"  {key:<12} {payload['questions_per_second']:.2f} q/s "
            f"-> {payload['projected_hours']:.2f} h"
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(getattr(logging, str(args.log_level).upper(), logging.INFO))

    stages: List[str]
    if args.all or args.stage == "all":
        stages = list(STAGES)
    elif args.stage:
        stages = [args.stage]
    elif args.smoke:
        stages = list(STAGES)
    else:
        parser.print_help()
        print("\nNothing to do: pass --stage, --all, or --smoke.")
        return 2

    try:
        ctx = build_context(
            config_path=args.config,
            results_dir=args.results_dir,
            datasets=args.datasets,
            model=args.model,
            smoke=args.smoke,
            dry_run=args.dry_run,
            resume=args.resume,
        )
    except RunMetaMismatch as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    ctx.note(
        f"qprobe {'smoke' if ctx.smoke else 'run'} | model={ctx.model_id} | "
        f"datasets={list(ctx.datasets)} | results={ctx.results_dir} | "
        f"device={ctx.device} nli={ctx.nli_device} | dry_run={ctx.dry_run}"
    )

    started = time.time()
    results = run_all(ctx, stages=stages)
    total = time.time() - started

    if ctx.dry_run:
        print("\nDry run complete: wiring exercised, no models loaded, no data downloaded.")
        for record in results:
            print(f"  stage {record['stage']:<12} ok ({record['seconds']:.2f}s)")
        return 0

    throughputs = _print_stage_throughput(results)
    _print_accuracy(ctx)
    if ctx.smoke:
        _print_review_rows(ctx, n=30)
        _print_projection(ctx, throughputs)

    print(f"\nTotal time: {total:.1f}s")
    status = {
        "smoke": ctx.smoke,
        "stages": [record["stage"] for record in results],
        "total_seconds": total,
        "results_dir": str(ctx.results_dir),
    }
    print(json.dumps(status, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
