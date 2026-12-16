"""Prompts for closed-book generation, verbalized confidence, and P(True)."""

from __future__ import annotations

import re
from typing import Tuple


def build_closed_book_prompt(
    question: str,
    few_shot: bool = True,
    template_name: str = "qwen2",
) -> str:
    """Build closed-book answer prompt.

    System: ask for shortest possible answer (a few words, no explanation).
    2-3 fixed few-shot examples NOT from any dataset used.
    """
    system = """You are a helpful assistant. Answer the user's question with the 
shortest possible answer—a few words only. No explanation, no reasoning, 
just the answer."""

    # Fixed few-shot examples (not from any dataset used in this project)
    few_shot_examples = [
        ("What is the capital of France? ", "Paris"),
        ("Who wrote 'Romeo and Juliet'? ", "William Shakespeare"),
        ("What is the largest planet in our solar system? ", "Jupiter"),
    ]

    user_prompt = f"Question: {question}\nAnswer:"

    if few_shot:
        # Insert few-shot examples
        prompt_parts = [system]
        for q, a in few_shot_examples:
            prompt_parts.append(f"Question: {q}\nAnswer: {a}")
        prompt_parts.append(user_prompt)
        prompt = "\n\n".join(prompt_parts)
    else:
        prompt = f"{system}\n\n{user_prompt}"

    return prompt


def build_verbalized_confidence_prompt(
    question: str,
    template_name: str = "qwen2",
) -> str:
    """Build prompt for verbalized confidence (Tian et al. style).

    Asks for the answer and a confidence from 0 to 100.
    """
    system = """You are a helpful assistant. Answer the user's question 
briefly, then provide a confidence rating from 0 to 100 where 0 means 
complete uncertainty and 100 means absolute certainty.

Format your answer as:
Answer: [your answer]
Confidence: [0-100]"""

    user_prompt = f"Question: {question}"

    prompt = f"{system}\n\n{user_prompt}"
    return prompt


def build_ptrue_prompt(
    question: str,
    proposed_answer: str,
    template_name: str = "qwen2",
) -> str:
    """Build P(True) prompt.

    Format: "Question / Proposed answer / Is the proposed answer: (A) True (B) False"
    """
    prompt = f"""Question: {question}

Proposed answer: {proposed_answer}

Is the proposed answer: (A) True (B) False"""

    return prompt


def parse_verbalized_confidence(text: str) -> Tuple[Optional[int], bool]:
    """Parse confidence from 0-100 from model output.

    Returns (confidence, parse_success).
    If parse fails, returns (None, False).
    """
    # Look for "Confidence: N" where N is 0-100
    patterns = [
        r"Confidence:\s*(\d{1,2})",
        r"confidence\s*[:]\s*(\d{1,2})",
        r"Confidence\s*[:]\s*(\d{1,2})",
    ]
    for pattern in patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            val = int(m.group(1))
            if 0 <= val <= 100:
                return val, True

    # Also try to find any number 0-100 at end of line
    m = re.search(r"(\d{1,2})\s*$", text, re.MULTILINE)
    if m:
        val = int(m.group(1))
        if 0 <= val <= 100:
            return val, True

    return None, False
