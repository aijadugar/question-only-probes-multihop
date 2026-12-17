"""P(True): normalized next-token probability of True vs False.

``P(True) = p_T / (p_T + p_F)`` read from one forward pass over the P(True)
prompt (Kadavath et al. 2022). The error score is ``1 - P(True)``.

A missing/ambiguous True-False token pair raises instead of guessing, and a
non-finite logit vector raises :class:`~qprobe.numerics.NonFiniteError`.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ..numerics import check_finite, resolve_device
from ..prompts import ptrue_messages

logger = logging.getLogger(__name__)

METHOD_PTRUE = "ptrue"


def ptrue_error(ptrue: float) -> float:
    """Orient P(True) as an error score: ``1 - P(True)``."""
    if ptrue is None or not np.isfinite(ptrue):
        return float("nan")
    return float(1.0 - float(ptrue))


def normalized_ptrue(pt_logit: float, pf_logit: float) -> float:
    """``p_T / (p_T + p_F)`` computed stably from the two class logits."""
    logits = np.asarray([pt_logit, pf_logit], dtype=np.float64)
    shifted = logits - np.max(logits)
    probs = np.exp(shifted) / np.sum(np.exp(shifted))
    return float(probs[0])


def _first_token_id(tokenizer: Any, candidates: Sequence[str]) -> int:
    """First-token id for the first candidate string that is a single token."""
    fallback = None
    for text in candidates:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        if not ids:
            continue
        if len(ids) == 1:
            return int(ids[0])
        if fallback is None:
            fallback = int(ids[0])
    if fallback is None:
        raise ValueError(
            f"None of the candidates {list(candidates)} tokenizes to a non-empty id sequence"
        )
    logger.warning("No single-token encoding for %s; using the first token", candidates)
    return fallback


def choice_token_ids(tokenizer: Any) -> Tuple[int, int]:
    """``(true_id, false_id)`` used for the P(True) readout."""
    true_id = _first_token_id(tokenizer, (" True", "True", " true", "true"))
    false_id = _first_token_id(tokenizer, (" False", "False", " false", "false"))
    if true_id == false_id:
        raise ValueError("True and False resolve to the same token id; cannot compute P(True)")
    return true_id, false_id


def compute_ptrue(
    model: Any,
    tokenizer: Any,
    questions: Sequence[str],
    proposed_answers: Sequence[str],
    *,
    batch_size: int = 4,
    device: str = "cuda:0",
    renderer: Any = None,
) -> List[Dict[str, Any]]:
    """One forward pass per question; returns ``ptrue``/``error`` records."""
    import torch

    if len(questions) != len(proposed_answers):
        raise ValueError("questions and proposed_answers must have equal length")
    if renderer is None:
        from ..models import render_prompt

        renderer = render_prompt

    device = resolve_device(device)
    true_id, false_id = choice_token_ids(tokenizer)
    prompts = [
        renderer(tokenizer, ptrue_messages(q, a))
        for q, a in zip(questions, proposed_answers, strict=True)
    ]
    records: List[Dict[str, Any]] = []
    for start in range(0, len(prompts), max(1, batch_size)):
        chunk = prompts[start : start + max(1, batch_size)]
        encoded = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(device)
        with torch.no_grad():
            outputs = model(
                input_ids=encoded.input_ids,
                attention_mask=encoded.attention_mask,
                use_cache=False,
            )
        logits = outputs.logits[:, -1, :].float()
        check_finite(logits, where="P(True) readout logits")
        for row in range(logits.shape[0]):
            ptrue = normalized_ptrue(
                float(logits[row, true_id].item()), float(logits[row, false_id].item())
            )
            records.append({"ptrue": ptrue, "error": ptrue_error(ptrue), "failed": False})
    return records


def score_column(records: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Error-score column for the metric layer."""
    return np.asarray([record.get("error", np.nan) for record in records], dtype=float)
