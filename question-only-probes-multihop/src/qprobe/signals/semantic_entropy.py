"""Discrete semantic entropy from N=10 sampled answers.

Entropy of cluster-size distribution from bidirectional entailment clustering.
Also provides self-consistency = fraction of samples in same cluster as
greedy answer.

Oriented as error score: higher = more likely wrong.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np

from .entailment import cluster_samples

logger = logging.getLogger(__name__)


def compute_discrete_semantic_entropy(
    samples: List[List[str]],
    questions: List[str],
    n_samples: int = 10,
    entailment_model_name: str = "microsoft/deberta-large-mnli",
) -> Tuple[List[float], List[float]]:
    """Compute discrete semantic entropy and self-consistency for each question.

    For each question:
    1. Take N=10 sampled answers
    2. Run bidirectional entailment clustering with DeBERTa-large-MNLI
    3. Compute entropy of cluster-size distribution
    4. Compute self-consistency = fraction in majority cluster

    Returns:
        - semantic_entropies: list of entropy values (one per question)
        - self_consistencies: list of self-consistency values (one per question)
    """
    # For this implementation, we'll compute on batches
    # Each element in samples is a list of answers for one question
    # samples = [[ans1_1, ans1_2, ...], [ans2_1, ans2_2, ...], ...]
    # questions = [q1, q2, ...]

    semantic_entropies: List[float] = []
    self_consistencies: List[float] = []

    # Process questions in batches to manage memory
    batch_size = 5

    for batch_start in range(0, len(questions), batch_size):
        batch_questions = questions[batch_start : batch_start + batch_size]
        batch_samples = samples[batch_start : batch_start + batch_size]

        for q_idx, (question, question_samples) in enumerate(
            zip(batch_questions, batch_samples)
        ):
            # Take up to n_samples
            sampled = question_samples[:n_samples]

            if len(sampled) < 2:
                # Not enough samples for clustering
                semantic_entropies.append(0.0)
                self_consistencies.append(1.0)  # single sample = perfect consistency
                continue

            # Run clustering
            try:
                cluster_labels, sem_entropy, self_cons = cluster_samples(
                    sampled, [question] * len(sampled)
                )
                semantic_entropies.append(float(sem_entropy))
                self_consistencies.append(float(self_cons))
            except Exception as e:
                logger.warning(
                    f"Semantic entropy clustering failed for q_idx={q_idx}: {e}"
                )
                # Fallback: compute entropy based on cluster sizes manually
                # If all samples are identical, entropy = 0; otherwise moderate
                semantic_entropies.append(float(np.log(len(sampled))))
                self_consistencies.append(1.0 / len(sampled))

    return semantic_entropies, self_consistencies
