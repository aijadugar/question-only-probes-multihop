"""Answer normalization and correctness labels.

Primary label (``correct_contain``) = the normalized prediction contains a gold
alias as a whole-word span, with a guard: gold aliases shorter than 3
characters must match exactly (otherwise "no" matches "north", "1" matches
"2021", ...). Strict exact match and token F1 are also reported so the paper
can show label-sensitivity.

Everything here is pure-Python + ``re``; no model, no dataset download.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Iterable, List, Sequence

#: Gold aliases shorter than this many characters must match exactly.
MIN_CONTAINMENT_ALIAS_LEN = 3

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = re.compile(r"[^\w\s]")
_WS = re.compile(r"\s+")


def normalize_answer(text: str) -> str:
    """Lowercase, strip articles and punctuation, squash whitespace.

    Idempotent: ``normalize_answer(normalize_answer(x)) == normalize_answer(x)``.
    """
    if text is None:
        return ""
    lowered = str(text).lower().strip()
    lowered = _ARTICLES.sub(" ", lowered)
    lowered = _PUNCT.sub(" ", lowered)
    return _WS.sub(" ", lowered).strip()


#: Backwards-compatible private alias (older call sites used ``_normalize_answer``).
_normalize_answer = normalize_answer


def normalize_gold(gold_answers: Iterable[str]) -> List[str]:
    """Normalize and deduplicate gold aliases, dropping empty strings."""
    seen: List[str] = []
    for alias in gold_answers:
        norm = normalize_answer(alias)
        if norm and norm not in seen:
            seen.append(norm)
    return seen


def exact_match(prediction: str, gold_answers: Sequence[str]) -> bool:
    """True iff the normalized prediction equals a normalized gold alias."""
    pred = normalize_answer(prediction)
    if not pred:
        return False
    return pred in normalize_gold(gold_answers)


def _contains_whole_words(haystack: str, needle: str) -> bool:
    """Whole-word containment of ``needle`` in the normalized ``haystack``."""
    if not needle:
        return False
    return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", haystack) is not None


def contain_match(
    prediction: str,
    gold_answers: Sequence[str],
    *,
    min_alias_len: int = MIN_CONTAINMENT_ALIAS_LEN,
) -> bool:
    """Containment correctness with the short-alias exact-match guard.

    * alias length >= ``min_alias_len``: whole-word span inside the prediction;
    * alias length <  ``min_alias_len``: the whole normalized prediction must
      equal the alias (no substring games on "no", "12", "a").
    """
    pred = normalize_answer(prediction)
    if not pred:
        return False
    for gold in normalize_gold(gold_answers):
        if gold == pred:
            return True
        if len(gold) < min_alias_len:
            continue  # short aliases only count on an exact match
        if _contains_whole_words(pred, gold):
            return True
    return False


def token_f1(prediction: str, gold_answers: Sequence[str]) -> float:
    """Best token-level F1 over gold aliases (SQuAD-style multiset overlap)."""
    pred_tokens = normalize_answer(prediction).split()
    if not pred_tokens:
        return 0.0
    best = 0.0
    for gold in normalize_gold(gold_answers):
        gold_tokens = gold.split()
        if not gold_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gold_tokens)
        overlap = sum(common.values())
        if overlap == 0:
            continue
        precision = overlap / len(pred_tokens)
        recall = overlap / len(gold_tokens)
        best = max(best, 2 * precision * recall / (precision + recall))
    return float(best)


def compute_correctness(
    prediction: str,
    gold_answers: Sequence[str],
    *,
    use_contain: bool = True,
) -> Dict[str, object]:
    """All three correctness views for one prediction."""
    return {
        "correct_contain": bool(contain_match(prediction, gold_answers))
        if use_contain
        else bool(exact_match(prediction, gold_answers)),
        "exact_match": bool(exact_match(prediction, gold_answers)),
        "f1": token_f1(prediction, gold_answers),
    }


def label_from_prediction(
    prediction: str, gold_answers: Sequence[str], *, use_contain: bool = True
) -> int:
    """Integer error label: 0 = correct, 1 = wrong (the probe target)."""
    return 0 if compute_correctness(prediction, gold_answers, use_contain=use_contain)[
        "correct_contain"
    ] else 1


def label_distribution(labels: Iterable[int]) -> Dict[str, float]:
    """Counts and shares of correct / wrong, for the under-5% class warning."""
    values = [int(x) for x in labels]
    n = len(values)
    if n == 0:
        return {"n": 0, "n_wrong": 0, "n_correct": 0, "share_wrong": float("nan")}
    n_wrong = sum(values)
    return {
        "n": n,
        "n_wrong": n_wrong,
        "n_correct": n - n_wrong,
        "share_wrong": n_wrong / n,
    }


def warn_if_imbalanced(
    labels: Iterable[int], *, split_name: str, min_share: float = 0.05
) -> bool:
    """Log loudly if either class is under ``min_share`` of the split.

    Returns True when a warning was emitted. Never fixes the data -- the paper
    must report what is actually there.
    """
    import logging

    dist = label_distribution(labels)
    if dist["n"] == 0:
        logging.getLogger(__name__).warning("Split %r is empty", split_name)
        return True
    share_wrong = dist["share_wrong"]
    if share_wrong < min_share or (1.0 - share_wrong) < min_share:
        logging.getLogger(__name__).warning(
            "CLASS IMBALANCE in %r: %.1f%% wrong / %.1f%% correct (n=%d). "
            "AUROC CIs will be wide; report this in the paper.",
            split_name,
            100 * share_wrong,
            100 * (1 - share_wrong),
            dist["n"],
        )
        return True
    return False


def duplicate_questions(examples: Iterable[object]) -> Dict[str, List[str]]:
    """Map normalized question -> ids, for questions appearing more than once.

    ``examples`` may be objects with ``.question``/``.id`` or dicts with the
    same keys.
    """
    seen: Dict[str, List[str]] = {}
    for ex in examples:
        question = ex["question"] if isinstance(ex, dict) else ex.question
        example_id = ex["id"] if isinstance(ex, dict) else ex.id
        key = normalize_answer(question)
        seen.setdefault(key, []).append(str(example_id))
    return {q: ids for q, ids in seen.items() if len(ids) > 1}


def cross_split_duplicates(
    probe_train: Iterable[object], test: Iterable[object]
) -> Dict[str, List[str]]:
    """Normalized questions present in BOTH probe-train and test, with test ids.

    Returns ``{normalized_question: [test_id, ...]}``. The pipeline removes
    these from test so the probe cannot memorise the test question.
    """
    train_keys = {
        normalize_answer(ex["question"] if isinstance(ex, dict) else ex.question)
        for ex in probe_train
    }
    clashes: Dict[str, List[str]] = {}
    for ex in test:
        question = ex["question"] if isinstance(ex, dict) else ex.question
        example_id = ex["id"] if isinstance(ex, dict) else ex.id
        key = normalize_answer(question)
        if key in train_keys:
            clashes.setdefault(key, []).append(str(example_id))
    return clashes
