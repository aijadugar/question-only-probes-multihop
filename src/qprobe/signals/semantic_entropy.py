"""Discrete semantic entropy (N=10 sampled answers, entailment clustering).

``H_SE(x) = -sum_k p(C_k|x) log p(C_k|x)`` with ``p(C_k|x) = (1/N) sum_j
1[s_j in C_k]``; the entropy itself is the ERROR score (higher = more semantic
spread = more likely wrong).

No silent fallback: if clustering fails for a question the value is NaN with
``failed=True``; the caller stores that and the metric layer excludes it and
reports the count.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Sequence

import numpy as np

from ..entailment import (
    NLIScorer,
    cluster_entropy,
    mutual_entailment_clusters,
)

logger = logging.getLogger(__name__)

METHOD_SEMANTIC_ENTROPY = "semantic_entropy"


def discrete_semantic_entropy(
    cluster_labels: Sequence[int], n_samples: int | None = None
) -> float:
    """Entropy of the cluster-size distribution (natural log)."""
    n = n_samples if n_samples is not None else len(cluster_labels)
    return cluster_entropy(cluster_labels, n)


def compute_semantic_entropy(
    questions: Sequence[str],
    samples: Sequence[Sequence[str]],
    *,
    n_samples: int = 10,
    scorer: NLIScorer | None = None,
) -> List[Dict[str, Any]]:
    """Per-question semantic entropy records.

    Each record: ``{"id_index", "semantic_entropy", "n_samples", "failed"}``.
    ``n_samples`` is how many usable samples the question actually had; a
    question with fewer than 2 is recorded as failed rather than given an
    invented entropy.
    """
    if len(questions) != len(samples):
        raise ValueError(
            f"questions ({len(questions)}) and samples ({len(samples)}) length mismatch"
        )
    records: List[Dict[str, Any]] = []
    for index, (question, question_samples) in enumerate(zip(questions, samples, strict=True)):
        usable = [str(s).strip() for s in list(question_samples)[:n_samples]]
        usable = [s for s in usable if s]
        if len(usable) < 2:
            records.append(
                {
                    "id_index": index,
                    "semantic_entropy": float("nan"),
                    "n_samples": len(usable),
                    "failed": True,
                    "failure_reason": "fewer than 2 non-empty samples",
                }
            )
            continue
        try:
            if scorer is None:
                raise RuntimeError("an NLIScorer is required to cluster samples")
            matrix = scorer.entailment_matrix(question, usable)
            labels = mutual_entailment_clusters(len(usable), matrix)
            value = float(cluster_entropy(labels, len(usable)))
            records.append(
                {
                    "id_index": index,
                    "semantic_entropy": value,
                    "n_samples": len(usable),
                    "failed": False,
                }
            )
        except Exception as exc:  # noqa: BLE001 - recorded, never imputed
            logger.warning("Semantic entropy failed for question %d: %s", index, exc)
            records.append(
                {
                    "id_index": index,
                    "semantic_entropy": float("nan"),
                    "n_samples": len(usable),
                    "failed": True,
                    "failure_reason": f"{type(exc).__name__}: {exc}",
                }
            )
    return records


def failure_count(records: Sequence[Dict[str, Any]]) -> int:
    """How many records carry ``failed=True`` (reported alongside metrics)."""
    return sum(1 for record in records if record.get("failed"))


def entropies(records: Sequence[Dict[str, Any]]) -> np.ndarray:
    """The entropy column, with failures as NaN (for ``metrics.drop_nonfinite``)."""
    return np.asarray(
        [record.get("semantic_entropy", float("nan")) for record in records], dtype=float
    )
