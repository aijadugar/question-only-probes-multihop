"""Unified example schema for all datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Example:
    """Unified record for all datasets.

    Attributes:
        id: Unique example ID.
        dataset: Name of the dataset (e.g. "triviaqa", "hotpotqa").
        question: The question text.
        gold_answers: List of gold answer strings (including aliases).
        qtype: Question type/category (e.g. "bridge", "comparison", or None).
        hops: Number of hops (int or None).
        answer_is_yesno: Whether the answer is yes/no (bool).
    """

    id: str
    dataset: str
    question: str
    gold_answers: List[str] = field(default_factory=list)
    qtype: Optional[str] = None
    hops: Optional[int] = None
    answer_is_yesno: bool = False
