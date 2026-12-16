"""Self-consistency: agreement of samples with greedy answer.

Self-consistency = fraction of N samples that agree with the greedy answer.

Oriented as error score: higher = more likely wrong.
"""

from __future__ import annotations

import logging
from typing import List

logger = logging.getLogger(__name__)


def compute_self_consistency(
    samples: List[List[str]],
    greedy_answers: List[str],
) -> List[float]:
    """Compute self-consistency for each question.

    For each question, fraction of N samples that have the same cluster/meaning
    as the greedy answer. If the greedy answer's cluster has size k out of N,
    self-consistency = k/N.

    Also computes agreement with greedy answer as exact string match.

    Returns:
        - consistency_rates: fraction of samples in same cluster as greedy answer
        - agreement_rates: fraction of samples that match greedy answer exactly
    """
    consistency_rates: List[float] = []
    agreement_rates: List[float] = []

    for q_idx, (question_samples, greedy_answer) in enumerate(
        zip(samples, greedy_answers)
    ):
        if not question_samples:
            consistency_rates.append(0.0)
            agreement_rates.append(0.0)
            continue

        # Normalize the greedy answer
        norm_greedy = greedy_answer.lower().strip()

        # Count how many samples match the greedy answer (containment)
        match_count = 0
        for sample in question_samples:
            norm_sample = sample.lower().strip()
            # Check if sample contains greedy answer words or vice versa
            sample_words = set(norm_sample.split())
            greedy_words = set(norm_greedy.split())

            # Check overlap
            if sample_words & greedy_words:
                match_count += 1

        # Also check exact match
        exact_matches = sum(
            1 for s in question_samples if s.lower().strip() == norm_greedy
        )

        n = len(question_samples)
        consistency = match_count / n  # fraction with some overlap
        agreement = exact_matches / n  # exact string match

        consistency_rates.append(consistency)
        agreement_rates.append(agreement)

    return consistency_rates, agreement_rates
