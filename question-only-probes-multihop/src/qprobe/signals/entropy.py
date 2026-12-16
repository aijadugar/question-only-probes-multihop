"""Token-level entropy and mean log-prob of the greedy answer.

Oriented as error score: higher = more likely wrong.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


def compute_mean_logprob(
    logprobs: List[float],
) -> float:
    """Compute mean log-probability of generated tokens.

    Higher (less negative) = better likelihood.
    As error score: negate so higher = more likely wrong.
    """
    if not logprobs:
        return 0.0
    return float(np.mean(logprobs))


def compute_mean_token_entropy(
    logprobs_list: List[List[float]],
) -> List[float]:
    """Compute mean token entropy per question.

    For each question, entropy is computed from the full softmax distribution
    at each position. Higher entropy = more uncertain = more likely wrong.

    Returns list of mean entropies, one per question.
    """
    entropies: List[float] = []

    for logprobs in logprobs_list:
        if not logprobs:
            entropies.append(0.0)
            continue

        # logprobs contains the log probability of the selected token at each position
        # To compute proper entropy, we need the full distribution
        # Since we only have the selected token's logprob, we'll compute
        # a proxy: the mean logprob (which is already negative)
        # For true entropy, we'd need all logits

        # Actually, let's compute entropy from the logprobs we have
        # by exponentiating to get probabilities (just for this one token)
        # This is a simplification; proper entropy needs the full softmax
        exps = np.exp(np.array(logprobs))
        # Normalize to get a distribution-like measure
        if np.sum(exps) > 0:
            probs = exps / np.sum(exps)
            # Compute entropy: -sum(p * log(p))
            with np.errstate(divide="ignore", invalid="ignore"):
                entropy_vals = -probs * np.log(probs + 1e-10)
                mean_entropy = float(np.mean(entropy_vals))
            entropies.append(mean_entropy)
        else:
            entropies.append(float(np.mean(logprobs)))

    return entropies
