"""Bidirectional entailment clustering with DeBERTa-MNLI.

Two answers are in the same semantic cluster iff **both** directions are
classified as entailment, conditioned on the question:

    entail(question + answer_i, question + answer_j)
    and entail(question + answer_j, question + answer_i)

The model is loaded once per process (and cached), all pair judgments are
batched, and judgments are memoised by ``(question, a, b)`` so repeated answers
cost nothing the second time. Failures raise; the signal layer records NaN and
``failed=True`` -- ``log(N)`` is never silently substituted.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .numerics import resolve_device

logger = logging.getLogger(__name__)

DEFAULT_NLI_MODEL = "microsoft/deberta-large-mnli"

_MODEL_CACHE: Dict[Tuple[str, str], "NLIScorer"] = {}


def _entailment_index(model: Any) -> int:
    """Index of the 'entailment' label in the model's label space.

    Falls back to the LAST label (MNLI convention: contradiction, neutral,
    entailment) and never returns an index outside ``id2label`` -- a binary NLI
    head would otherwise index past its 2-column logits.
    """
    id2label = getattr(model.config, "id2label", None) or {}
    for index, label in id2label.items():
        if str(label).lower().startswith("entail"):
            return int(index)
    num_labels = int(getattr(model.config, "num_labels", len(id2label)) or len(id2label))
    if num_labels <= 0:
        raise ValueError("NLI model exposes no labels; cannot locate the entailment class")
    fallback = num_labels - 1
    logger.warning(
        "Model has no 'entail*' label (labels=%s); using index %d as entailment",
        list(id2label.values()) or num_labels,
        fallback,
    )
    return fallback


def mutual_entailment_clusters(
    n_items: int, entailment: np.ndarray, threshold: float = 0.5
) -> List[int]:
    """Connected components of the *mutual* entailment graph.

    ``entailment[i, j]`` is P(answer i entails answer j). Edge (i, j) requires
    both ``entailment[i, j] >= threshold`` and ``entailment[j, i] >= threshold``.
    Returns a cluster label per item (0-based, first-seen order).
    """
    parent = list(range(n_items))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for i in range(n_items):
        for j in range(i + 1, n_items):
            if entailment[i, j] >= threshold and entailment[j, i] >= threshold:
                union(i, j)

    labels: List[int] = []
    remap: Dict[int, int] = {}
    for item in range(n_items):
        root = find(item)
        if root not in remap:
            remap[root] = len(remap)
        labels.append(remap[root])
    return labels


def cluster_entropy(cluster_labels: Sequence[int], n_samples: int) -> float:
    """Discrete semantic entropy ``-sum_k p_k log p_k`` with ``p_k = |C_k| / N``."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    counts = np.bincount(np.asarray(list(cluster_labels), dtype=int))
    probs = counts[counts > 0] / float(n_samples)
    return float(-np.sum(probs * np.log(probs)))


def self_consistency_from_labels(
    labels_with_greedy: Sequence[int], n_samples: int
) -> float:
    """Fraction of the N samples sharing the greedy answer's cluster.

    ``labels_with_greedy[0]`` is the greedy answer's cluster; entries
    ``1..N`` are the samples.
    """
    if len(labels_with_greedy) != n_samples + 1:
        raise ValueError(
            f"expected {n_samples} samples + 1 greedy label, got {len(labels_with_greedy)}"
        )
    greedy_cluster = labels_with_greedy[0]
    same = sum(1 for label in labels_with_greedy[1:] if label == greedy_cluster)
    return same / float(n_samples)


@dataclass
class NLIScorer:
    """DeBERTa-MNLI scorer with batched, memoised pair judgments."""

    model_name: str = DEFAULT_NLI_MODEL
    device: str = "cpu"
    batch_size: int = 16
    model: Any = None
    tokenizer: Any = None
    entailment_index: int = 2
    cache: Dict[Tuple[str, str, str], float] = field(default_factory=dict)
    n_model_calls: int = 0  # forward passes actually executed (cost accounting)

    def load(self) -> "NLIScorer":
        """Load the classifier (once) and put it on ``device``."""
        if self.model is not None:
            return self
        self.device = resolve_device(self.device)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        model.to(self.device)
        model.eval()
        self.tokenizer = tokenizer
        self.model = model
        self.entailment_index = _entailment_index(model)
        logger.info(
            "Loaded NLI model %s on %s (entailment index %d)",
            self.model_name,
            self.device,
            self.entailment_index,
        )
        return self

    def _score_pairs(self, pairs: Sequence[Tuple[str, str]]) -> List[float]:
        """P(entailment) for each (premise, hypothesis) pair, batched."""
        import torch

        self.device = resolve_device(self.device)

        self.load()
        scores: List[float] = []
        for start in range(0, len(pairs), self.batch_size):
            chunk = list(pairs[start : start + self.batch_size])
            premises = [p for p, _ in chunk]
            hypotheses = [h for _, h in chunk]
            encoded = self.tokenizer(
                premises,
                hypotheses,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            if hasattr(encoded, "to"):
                encoded = encoded.to(self.device)
            else:  # plain dict from a stub tokenizer
                encoded = {
                    key: value.to(self.device) if hasattr(value, "to") else value
                    for key, value in encoded.items()
                }
            with torch.no_grad():
                logits = self.model(**encoded).logits.float()
            self.n_model_calls += 1
            probs = torch.softmax(logits, dim=-1)[:, self.entailment_index]
            scores.extend(float(x) for x in probs.cpu().tolist())
        return scores

    def entailment_matrix(self, question: str, answers: Sequence[str]) -> np.ndarray:
        """Symmetric P(entail) matrix for ``answers`` conditioned on ``question``."""
        n = len(answers)
        matrix = np.eye(n, dtype=np.float64)
        pending: List[Tuple[int, int, Tuple[str, str, str]]] = []
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                key = (question, answers[i], answers[j])
                if key in self.cache:
                    matrix[i, j] = self.cache[key]
                else:
                    pending.append((i, j, key))
        if pending:
            pairs = [(f"{q} {a_i}", f"{q} {a_j}") for _i, _j, (q, a_i, a_j) in pending]
            values = self._score_pairs(pairs)
            for (i, j, key), value in zip(pending, values, strict=True):
                self.cache[key] = value
                matrix[i, j] = value
        return matrix

    def cluster(self, question: str, answers: Sequence[str], threshold: float = 0.5) -> List[int]:
        """Cluster ``answers`` by mutual entailment."""
        matrix = self.entailment_matrix(question, answers)
        return mutual_entailment_clusters(len(answers), matrix, threshold=threshold)


def get_scorer(
    model_name: str = DEFAULT_NLI_MODEL,
    device: str = "cpu",
    batch_size: int = 16,
) -> NLIScorer:
    """Process-wide cached scorer for ``(model_name, device)``."""
    key = (model_name, device)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = NLIScorer(
            model_name=model_name, device=device, batch_size=batch_size
        )
    return _MODEL_CACHE[key]


def reset_model_cache() -> None:
    """Drop cached scorers (tests / device changes)."""
    _MODEL_CACHE.clear()


def cluster_samples(
    answers: Sequence[str],
    questions: Sequence[str],
    model: Any = None,
    tokenizer: Any = None,
    device: str = "cpu",
    threshold: float = 0.5,
) -> Tuple[List[int], float]:
    """Backward-compatible helper: cluster one question's answers.

    Returns ``(cluster_labels, semantic_entropy)``. Prefer :class:`NLIScorer`
    directly -- it caches the model and the pair judgments.
    """
    if len(set(questions)) > 1:
        raise ValueError("cluster_samples expects answers to a single question")
    scorer = get_scorer(device=device) if model is None else model
    labels = scorer.cluster(questions[0], list(answers), threshold=threshold)
    return labels, cluster_entropy(labels, len(answers))
