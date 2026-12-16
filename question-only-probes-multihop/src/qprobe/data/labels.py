"""Answer normalization and correctness labels.

Primary correctness = normalized prediction equals ANY normalized gold alias,
OR the normalized gold alias appears as a whole-word substring of the prediction
(containment match).

Also computes strict exact match and token F1.
Primary label for probes and metrics is `correct_contain`; report strict-EM
sensitivity.
"""

from __future__ import annotations

import re
from typing import List


def _normalize_answer(text: str) -> str:
    """Lowercase, strip articles, punctuation, extra whitespace.

    Same normalization used for both gold and prediction.
    """
    text = text.lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def exact_match(prediction: str, gold_answers: List[str]) -> bool:
    """Strict exact match: normalized prediction equals ANY normalized gold."""
    pred = _normalize_answer(prediction)
    norm_gold = [_normalize_answer(a) for a in gold_answers]
    return pred in norm_gold


def contain_match(prediction: str, gold_answers: List[str]) -> bool:
    """Containment match: any normalized gold alias appears as a whole-word
    substring of the normalized prediction.

    This is the primary correctness label for probes.
    """
    pred = _normalize_answer(prediction)
    norm_gold = [_normalize_answer(a) for a in gold_answers]
    for gold in norm_gold:
        # Check whole-word substring match
        words = re.findall(r"\b\w+\b", pred)
        if gold in words:
            return True
        # Also check if gold is a substring of any word
        for word in words:
            if gold in word:
                return True
    return False


def token_f1(prediction: str, gold_answers: List[str]) -> float:
    """Token F1 between prediction and best gold answer."""
    pred_tokens = _normalize_answer(prediction).split()
    best_f1 = 0.0
    for gold in gold_answers:
        gold_tokens = _normalize_answer(gold).split()
        if not pred_tokens or not gold_tokens:
            continue
        # Count common tokens
        common = {}
        for token in pred_tokens:
            common[token] = common.get(token, 0) + 1
        overlapping = 0
        for token in gold_tokens:
            if token in common:
                overlapping += min(common[token], 1)
        if len(pred_tokens) == 0 or len(gold_tokens) == 0:
            f1 = 0.0
        else:
            precision = overlapping / len(pred_tokens)
            recall = overlapping / len(gold_tokens)
            if precision + recall > 0:
                f1 = 2 * precision * recall / (precision + recall)
            else:
                f1 = 0.0
        best_f1 = max(best_f1, f1)
    return best_f1


def compute_correctness(
    prediction: str,
    gold_answers: List[str],
    use_contain: bool = True,
) -> dict:
    """Compute correctness labels for a single prediction.

    Returns dict with:
        - correct_contain: bool (primary for probes)
        - exact_match: bool (strict EM)
        - f1: float (token F1)
    """
    return {
        "correct_contain": contain_match(prediction, gold_answers),
        "exact_match": exact_match(prediction, gold_answers),
        "f1": token_f1(prediction, gold_answers),
    }
