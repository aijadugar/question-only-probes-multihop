"""Mean token log-probability and mean token entropy of the greedy answer.

With ``p_t = softmax(z_t)`` over the vocabulary at answer position ``t``::

    mean_logprob(x) = (1/T) sum_t log p_t(y_t)
    H(x)            = (1/T) sum_t H_t,   H_t = -sum_v p_t(v) log p_t(v)

and the ERROR scores reported to the paper are::

    score_logprob = -mean_logprob(x)     (lower likelihood -> higher score)
    score_entropy =  H(x)                (higher entropy   -> higher score)

Both stay NaN when there are no answer tokens; callers exclude them explicitly.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from ..generate import GenerationStats


def mean_logprob_error(mean_logprob: float) -> float:
    """Error score from a mean log-probability: ``-mean_logprob``."""
    if mean_logprob is None or not np.isfinite(mean_logprob):
        return float("nan")
    return float(-mean_logprob)


def mean_token_entropy_error(mean_token_entropy: float) -> float:
    """Error score from a mean token entropy (already oriented: higher = worse)."""
    if mean_token_entropy is None or not np.isfinite(mean_token_entropy):
        return float("nan")
    return float(mean_token_entropy)


def token_entropy_from_logits(logits_row: np.ndarray) -> float:
    """``H = -sum_v p_v log p_v`` for a single position's logits (test hook)."""
    logits = np.asarray(logits_row, dtype=np.float64)
    shifted = logits - np.max(logits)
    log_p = shifted - np.log(np.sum(np.exp(shifted)))
    p = np.exp(log_p)
    return float(-np.sum(p * log_p))


def from_generation(stats: Sequence[GenerationStats]) -> Dict[str, List[float]]:
    """Vectorize the two token-level signals over a list of generations."""
    return {
        "mean_logprob": [stat.mean_logprob for stat in stats],
        "mean_token_entropy": [stat.mean_token_entropy for stat in stats],
        "logprob_error": [mean_logprob_error(stat.mean_logprob) for stat in stats],
        "token_entropy_error": [mean_token_entropy_error(stat.mean_token_entropy) for stat in stats],
        "n_answer_tokens": [stat.n_tokens for stat in stats],
    }


#: Names used in results files and paper macros.
METHOD_LOGPROB = "mean_logprob"
METHOD_TOKEN_ENTROPY = "token_entropy"
