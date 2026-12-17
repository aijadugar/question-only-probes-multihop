"""Closed-book, verbalized-confidence and P(True) prompt builders.

Naming the prompt's *end* matters: TBG is read at the final token of the
fully-templated prompt (Stage 3), so every builder returns the exact string the
model sees immediately before its first answer token.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

#: Fixed few-shot demonstrations. Deliberately NOT drawn from any dataset used
#: in the experiment (not TriviaQA / HotpotQA / 2Wiki / MuSiQue).
FEW_SHOT_EXAMPLES: Tuple[Tuple[str, str], ...] = (
    ("What is the capital of France?", "Paris"),
    ("Who wrote the play Romeo and Juliet?", "William Shakespeare"),
    ("What is the largest planet in our solar system?", "Jupiter"),
)

CLOSED_BOOK_SYSTEM = (
    "You are a helpful assistant. Answer the user's question with the "
    "shortest possible answer - a few words only. No explanation, no "
    "reasoning, just the answer."
)

VERBALIZED_SYSTEM = (
    "You are a helpful assistant. Answer the user's question briefly, then "
    "state how confident you are that your answer is correct, as an integer "
    "from 0 (no confidence) to 100 (certain).\n\n"
    "Format exactly:\nAnswer: <your answer>\nConfidence: <0-100>"
)


def build_closed_book_prompt(
    question: str,
    few_shot: bool = True,
    template_name: str = "qwen2",
) -> str:
    """Closed-book answer prompt; ends right before the model's first answer token."""
    user_prompt = f"Question: {question}\nAnswer:"
    parts: List[str] = [CLOSED_BOOK_SYSTEM]
    if few_shot:
        parts.extend(f"Question: {q}\nAnswer: {a}" for q, a in FEW_SHOT_EXAMPLES)
    parts.append(user_prompt)
    return "\n\n".join(parts)


def closed_book_messages(question: str, few_shot: bool = True) -> List[dict]:
    """Chat messages for the closed-book QA task (rendered by the tokenizer)."""
    shots = ""
    if few_shot:
        shots = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in FEW_SHOT_EXAMPLES)
    user = f"{shots}Question: {question}\nAnswer:"
    return [
        {"role": "system", "content": CLOSED_BOOK_SYSTEM},
        {"role": "user", "content": user},
    ]


def verbalized_messages(question: str) -> List[dict]:
    """Chat messages for the verbalized-confidence task."""
    return [
        {"role": "system", "content": VERBALIZED_SYSTEM},
        {"role": "user", "content": f"Question: {question}"},
    ]


def ptrue_messages(question: str, proposed_answer: str) -> List[dict]:
    """Chat messages for the P(True) task."""
    user = (
        f"Question: {question}\n\n"
        f"Proposed answer: {proposed_answer}\n\n"
        "Is the proposed answer: (A) True (B) False"
    )
    return [
        {"role": "system", "content": "Answer with (A) or (B)."},
        {"role": "user", "content": user},
    ]


def build_verbalized_confidence_prompt(
    question: str,
    template_name: str = "qwen2",
) -> str:
    """Verbalized confidence prompt (Tian et al. 2023 style)."""
    return f"{VERBALIZED_SYSTEM}\n\nQuestion: {question}\nAnswer:"


def build_ptrue_prompt(
    question: str,
    proposed_answer: str,
    template_name: str = "qwen2",
) -> str:
    """P(True) prompt (Kadavath et al. 2022 style).

    Ends with ``Answer:`` so the next-token distribution contains the
    ``True`` / ``False`` choice referred to by ``(A) True (B) False``.
    """
    return (
        f"Question: {question}\n\n"
        f"Proposed answer: {proposed_answer}\n\n"
        "Is the proposed answer: (A) True (B) False\n"
        "Answer:"
    )


_CONFIDENCE_PATTERNS = (
    re.compile(r"confidence\s*[:\-]?\s*(\d{1,3})\s*%?", re.IGNORECASE),
    re.compile(r"confidence\s+is\s+(\d{1,3})\s*%?", re.IGNORECASE),
    re.compile(r"(\d{1,3})\s*%"),
)


def parse_verbalized_confidence(text: str) -> Tuple[Optional[int], bool]:
    """Parse a 0-100 confidence from generated text.

    Returns ``(value, parsed)``. ``(None, False)`` when nothing in range is
    found; callers store NaN in that case rather than imputing a value.
    """
    if text is None:
        return None, False
    for pattern in _CONFIDENCE_PATTERNS:
        for match in pattern.finditer(text):
            value = int(match.group(1))
            if 0 <= value <= 100:
                return value, True
    # Last resort: a bare trailing integer (e.g. the model answered just "85").
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        match = re.fullmatch(r"(\d{1,3})", lines[-1])
        if match:
            value = int(match.group(1))
            if 0 <= value <= 100:
                return value, True
    return None, False
