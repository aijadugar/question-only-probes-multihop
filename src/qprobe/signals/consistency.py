"""Self-consistency: agreement of the N samples with the GREEDY answer.

The greedy answer is clustered *together with* the N samples (entailment
clustering), and::

    SC(x)           = (1/N) sum_j 1[s_j in C(a_greedy)]
    error score     = 1 - SC(x)

The greedy answer joins the clustering but is not counted in the numerator or
denominator. Exact string agreement is kept only as a diagnostic -- it is a
different (strictly weaker) quantity.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Sequence

import numpy as np

from ..entailment import NLIScorer, self_consistency_from_labels

logger = logging.getLogger(__name__)

METHOD_SELF_CONSISTENCY = "self_consistency"


def self_consistency_error(consistency: float) -> float:
    """Orient consistency (higher = better) as an error score (higher = worse)."""
    if consistency is None or not np.isfinite(consistency):
        return float("nan")
    return float(1.0 - consistency)


def exact_agreement(samples: Sequence[str], greedy: str) -> float:
    """Diagnostic only: fraction of samples whose normalized text equals greedy."""
    from ..data.labels import normalize_answer

    if not samples:
        return float("nan")
    target = normalize_answer(greedy)
    return float(sum(1 for s in samples if normalize_answer(s) == target) / len(samples))


def compute_self_consistency(
    questions: Sequence[str],
    samples: Sequence[Sequence[str]],
    greedy_answers: Sequence[str],
    *,
    n_samples: int = 10,
    scorer: NLIScorer | None = None,
) -> List[Dict[str, Any]]:
    """Per-question self-consistency records (greedy clustered with the samples).

    Each record: ``{"self_consistency", "error", "n_samples", "failed",
    "exact_agreement"}``. On failure ``self_consistency``/``error`` are NaN.
    """
    if not (len(questions) == len(samples) == len(greedy_answers)):
        raise ValueError("questions, samples and greedy_answers must have equal length")
    records: List[Dict[str, Any]] = []
    for index, (question, question_samples, greedy) in enumerate(
        zip(questions, samples, greedy_answers, strict=True)
    ):
        usable = [str(s).strip() for s in list(question_samples)[:n_samples]]
        usable = [s for s in usable if s]
        if not usable or not str(greedy).strip():
            records.append(
                {
                    "self_consistency": float("nan"),
                    "error": float("nan"),
                    "n_samples": len(usable),
                    "failed": True,
                    "failure_reason": "empty greedy answer or no samples",
                    "exact_agreement": float("nan"),
                }
            )
            continue
        try:
            if scorer is None:
                raise RuntimeError("an NLIScorer is required to cluster samples")
            texts = [str(greedy).strip()] + usable
            labels = scorer.cluster(question, texts)
            consistency = self_consistency_from_labels(labels, len(usable))
            records.append(
                {
                    "self_consistency": float(consistency),
                    "error": float(1.0 - consistency),
                    "n_samples": len(usable),
                    "failed": False,
                    "exact_agreement": exact_agreement(usable, str(greedy)),
                }
            )
        except Exception as exc:  # noqa: BLE001 - recorded, never imputed
            logger.warning("Self-consistency failed for question %d: %s", index, exc)
            records.append(
                {
                    "self_consistency": float("nan"),
                    "error": float("nan"),
                    "n_samples": len(usable),
                    "failed": True,
                    "failure_reason": f"{type(exc).__name__}: {exc}",
                    "exact_agreement": float("nan"),
                }
            )
    return records


def score_column(records: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Error-score column with NaNs preserved for explicit exclusion."""
    return np.asarray([record.get("error", np.nan) for record in records], dtype=float)
