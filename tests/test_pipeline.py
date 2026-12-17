"""Pipeline wiring without a model: resume, score alignment, evaluation."""

from __future__ import annotations

import json

import numpy as np
import pytest

from qprobe.config import load_config
from qprobe.data.schema import Example
from qprobe.data.splits import read_split, write_split
from qprobe.pipeline import (
    _gather_scores,
    _labels_for_split,
    build_context,
    records_by_id,
    review_rows,
    run_all,
    run_stage,
    score_from_payload,
)
from qprobe.utils import append_jsonl_many

DATASET = "triviaqa"
N_TRAIN, N_VAL, N_TEST = 12, 6, 10
LAYERS = [0, 1]


def _write_examples(path, split, n, offset):
    examples = [
        Example(
            id=f"{split}{i}",
            dataset=DATASET,
            question=f"Question {split} {i}?",
            gold_answers=[f"answer {i}"],
            hops=1,
        )
        for i in range(n)
    ]
    write_split(path, examples)
    return examples


def _write_features(ctx, split, examples, labels):
    rng = np.random.default_rng(abs(hash(split)) % 1000)
    features = rng.normal(size=(len(examples), len(LAYERS), 6))
    features[:, 0, :] += np.asarray(labels)[:, None] * 2.0
    np.save(ctx.path("features", f"{DATASET}_{split}_tbg.npy"), features.astype(np.float16))
    np.save(ctx.path("features", f"{DATASET}_{split}_slt.npy"), features.astype(np.float16))
    ctx.path("features", f"{DATASET}_{split}_ids.json").write_text(
        json.dumps(
            {
                "dataset": DATASET,
                "split": split,
                "ids": [ex.id for ex in examples],
                "layers": LAYERS,
                "shape": list(features.shape),
                "has_slt": [True] * len(examples),
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture
def toy_pipeline(tmp_path):
    """A complete, model-free results tree for one dataset."""
    ctx = build_context(
        config=load_config("configs/default.yaml"),
        results_dir=tmp_path / "results",
        datasets=(DATASET,),
    )
    rng = np.random.default_rng(7)
    for split, n in (("train", N_TRAIN), ("val", N_VAL), ("test", N_TEST)):
        examples = _write_examples(ctx.dataset_path(DATASET, split), split, n, 0)
        labels = rng.integers(0, 2, size=n)
        generation, correctness = [], []
        for example, label in zip(examples, labels, strict=True):
            answer = "right" if label == 0 else "wrong"
            generation.append(
                {
                    "id": example.id,
                    "dataset": DATASET,
                    "split": split,
                    "answer": answer,
                    "answer_token_ids": [11, 12],
                    "mean_logprob": float(-0.2 - 0.8 * label),
                    "mean_token_entropy": float(0.1 + 0.5 * label),
                    "n_answer_tokens": 2,
                }
            )
            correctness.append(
                {
                    "id": example.id,
                    "dataset": DATASET,
                    "split": split,
                    "correct_contain": label == 0,
                    "exact_match": label == 0,
                    "f1": float(1 - label),
                    "label": int(label),
                }
            )
        append_jsonl_many(ctx.raw_path("generation", DATASET, split), generation)
        append_jsonl_many(ctx.raw_path("correctness", DATASET, split), correctness)
        _write_features(ctx, split, examples, labels)

    # one simple frozen probe (identical for in-domain and transfer)
    probe_payload = {
        "layer": 0,
        "C": 1.0,
        "val_auroc": 0.7,
        "coef": [0.5, 0.1, -0.2, 0.3, 0.0, 0.0],
        "intercept": 0.0,
        "scaler_mean": [0.0] * 6,
        "scaler_scale": [1.0] * 6,
        "layer_curve": {"0": 0.7, "1": 0.6},
    }
    ctx.path("probes", f"{DATASET}.json").write_text(
        json.dumps({"dataset": DATASET, "tbg": probe_payload, "slt": probe_payload}),
        encoding="utf-8",
    )
    return ctx


def test_records_by_id_and_label_alignment(toy_pipeline):
    ctx = toy_pipeline
    records = records_by_id(ctx.raw_path("correctness", DATASET, "test"))
    assert len(records) == N_TEST
    ids = sorted(records)
    labels = _labels_for_split(ctx, DATASET, "test", ids)
    assert set(labels) <= {0, 1}
    assert labels.size == N_TEST


def test_gather_scores_aligns_every_method(toy_pipeline):
    gathered = _gather_scores(toy_pipeline, DATASET)
    assert len(gathered["labels"]) == N_TEST
    assert "tbg_probe" in gathered["methods"]
    assert "slt_probe" in gathered["methods"]
    for method in gathered["methods"]:
        assert gathered["scores"][method].shape == gathered["labels"].shape
    # the token signals are oriented as error scores
    assert np.all(np.isfinite(gathered["scores"]["mean_logprob"]))


def test_score_from_payload_matches_manual_arithmetic():
    payload = {
        "coef": [2.0, -1.0],
        "intercept": 0.5,
        "scaler_mean": [1.0, 1.0],
        "scaler_scale": [2.0, 4.0],
    }
    features = np.array([[3.0, 5.0]])
    z = (features - [1.0, 1.0]) / [2.0, 4.0]
    expected = 1.0 / (1.0 + np.exp(-(z @ [2.0, -1.0] + 0.5)))
    assert score_from_payload(payload, features)[0] == pytest.approx(expected[0])


def test_stage_evaluate_writes_metrics_and_costs(toy_pipeline):
    ctx = toy_pipeline
    result = run_stage(ctx, "evaluate")
    payload = json.loads(ctx.path("metrics", f"{DATASET}.json").read_text(encoding="utf-8"))
    assert payload["n_questions"] == N_TEST
    assert "tbg_probe" in payload["methods"]
    gaps = payload["transfer_gaps"]
    assert len(gaps) == 1
    assert gaps[0]["gap"] == pytest.approx(0.0, abs=1e-9)  # same probe both ways
    costs = json.loads(ctx.path("costs.json").read_text(encoding="utf-8"))
    assert "rows" in costs
    assert (ctx.path("manifests", "evaluate.json")).exists()
    assert result["stage"] == "evaluate"


def test_stage_evaluate_is_idempotent(toy_pipeline):
    ctx = toy_pipeline
    run_stage(ctx, "evaluate")
    first = ctx.path("metrics", f"{DATASET}.json").read_text(encoding="utf-8")
    run_stage(ctx, "evaluate")
    second = ctx.path("metrics", f"{DATASET}.json").read_text(encoding="utf-8")
    assert first == second


def test_review_rows_returns_question_gold_prediction_label(toy_pipeline):
    rows = review_rows(toy_pipeline, DATASET, "test", n=5)
    assert 0 < len(rows) <= 5
    for row in rows:
        assert set(row) == {"id", "question", "gold_aliases", "prediction", "correct_contain", "label"}
        assert row["label"] in (0, 1)


def test_dry_run_runs_every_stage_without_a_model(tmp_path):
    ctx = build_context(
        results_dir=tmp_path / "results",
        datasets=(DATASET,),
        dry_run=True,
        smoke=True,
    )
    results = run_all(ctx)
    assert [record["stage"] for record in results] == [
        "prepare",
        "generate",
        "sample",
        "verbalized",
        "probes",
        "evaluate",
        "figures",
        "paper",
    ]
    assert ctx.model is None


def test_cross_dataset_duplicates_are_removed_from_target_test(tmp_path):
    """A target-test question identical to a TriviaQA probe question is dropped."""
    from qprobe.pipeline import _remove_cross_dataset_duplicates

    ctx = build_context(
        config=load_config("configs/default.yaml"),
        results_dir=tmp_path / "results",
        datasets=("triviaqa", "hotpotqa"),
    )
    probe_pool = [
        Example(id="t1", dataset="triviaqa", question="Who wrote Hamlet?", gold_answers=["Shakespeare"]),
        Example(id="t2", dataset="triviaqa", question="Capital of Peru?", gold_answers=["Lima"]),
    ]
    write_split(ctx.dataset_path("triviaqa", "train"), probe_pool)
    write_split(ctx.dataset_path("triviaqa", "val"), [])
    target = [
        Example(id="h1", dataset="hotpotqa", question="who wrote hamlet", gold_answers=["Shakespeare"]),
        Example(id="h2", dataset="hotpotqa", question="Something else?", gold_answers=["x"]),
    ]
    write_split(ctx.dataset_path("hotpotqa", "test"), target)

    summary = {"datasets": {"hotpotqa": {"counts": {"test": 2}}}}
    report = _remove_cross_dataset_duplicates(ctx, summary)

    assert report["hotpotqa"]["duplicates_removed"] == 1
    remaining = read_split(ctx.dataset_path("hotpotqa", "test"))
    assert [ex.id for ex in remaining] == ["h2"]
    assert summary["datasets"]["hotpotqa"]["counts"]["test"] == 1
