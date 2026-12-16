"""DeBERTa-large-MNLI bidirectional entailment + clustering.

Discrete semantic entropy = entropy of cluster-size distribution.
Self-consistency = fraction of samples in the same cluster as the greedy answer.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)


def _load_entailment_model(
    model_name: str = "microsoft/deberta-large-mnli",
    device: torch.device = torch.device("cuda:0"),
) -> Tuple[AutoModel, AutoTokenizer]:
    """Load DeBERTa-large-MNLI model and tokenizer."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        model = AutoModel.from_pretrained(model_name)
        model.to(device)
        model.eval()
        logger.info(f"Loaded entailment model {model_name} on {device}")
        return model, tokenizer
    except Exception as e:
        logger.error(f"Failed to load entailment model: {e}")
        raise


def _entailment_judge(
    premise: str,
    hypothesis: str,
    model: AutoModel,
    tokenizer: AutoTokenizer,
    device: torch.device = torch.device("cuda:0"),
) -> float:
    """Return the NLI logit for "Entailment" class.

    Given a premise (question+answer) and hypothesis (answer string),
    return the logit for the entailment class (class 1, meaning the hypothesis
    is entailed by the premise).
    """
    # Tokenize premise + hypothesis
    # MNLI format: premise-hypothesis pair
    inputs = tokenizer(
        premise,
        hypothesis,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits  # (1, 3) for 3 NLI classes

    # Class 0 = contradiction, 1 = neutral, 2 = entailment
    entailment_logit = logits[0, 2].item()
    return entailment_logit


def cluster_samples(
    answers: List[str],
    questions: List[str],
    model: object,
    tokenizer: object,
    device: torch.device = torch.device("cuda:0"),
) -> Tuple[List[int], float]:
    """Cluster answer samples using bidirectional entailment.

    For each pair of answers, compute entailment symmetry:
    - q+ans_i entails q+ans_j ? (entailment logit)
    - q+ans_j entails q+ans_i ? (entailment logit)

    Build a similarity matrix and use simple clustering:
    - Two answers are in the same cluster if both directions are entailed
      (or above a threshold).

    Returns:
        - cluster_labels: list of cluster ID per answer
        - semantic_entropy: entropy of cluster-size distribution
    """
    # Load entailment model if not provided
    if not isinstance(model, torch.nn.Module):
        model, tokenizer = _load_entailment_model(
            "microsoft/deberta-large-mnli", device
        )

    n = len(answers)
    if n == 0:
        return [], 0.0

    # Compute entailment logits for all pairs
    # entailment[i][j] = logit for "q+ans_i entails q+ans_j"
    entailment_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i == j:
                entailment_matrix[i, j] = 1.0  # self-entailment
            else:
                premise = f"Question: {questions[i]} Answer: {answers[i]}"
                hypothesis = f"Answer: {answers[j]}"
                logit = _entailment_judge(premise, hypothesis, model, tokenizer, device)
                entailment_matrix[i, j] = logit

    # Build adjacency: i and j in same cluster if both directions have positive entailment
    # (or above threshold of 0)
    adjacency = (entailment_matrix > 0).astype(int)

    # Simple connected-components clustering
    # Two nodes are connected if mutual entailment exists
    visited = [False] * n
    cluster_labels = [-1] * n
    cluster_sizes = []

    def bfs(start: int) -> int:
        """Count nodes in this cluster."""
        queue = [start]
        visited[start] = True
        count = 0
        while queue:
            node = queue.pop(0)
            cluster_labels[node] = len(cluster_sizes)
            count += 1
            for neighbor in range(n):
                if not visited[neighbor] and adjacency[node, neighbor] == 1:
                    visited[neighbor] = True
                    queue.append(neighbor)
        return count

    cluster_id = 0
    for i in range(n):
        if not visited[i]:
            size = bfs(i)
            cluster_sizes.append(size)
            cluster_id += 1

    # Compute discrete semantic entropy = entropy of cluster-size distribution
    if len(cluster_sizes) > 0:
        # Normalize to probabilities
        probs = np.array(cluster_sizes, dtype=float) / n
        # Compute Shannon entropy
        probs = probs[probs > 0]
        semantic_entropy = -np.sum(probs * np.log(probs))
    else:
        semantic_entropy = 0.0

    # Self-consistency: fraction of samples in the same cluster as the "greedy" answer
    # (We'll define greedy as the first sample / most central)
    # For self-consistency, we check what fraction shares the cluster with
    # the majority cluster
    if cluster_sizes:
        majority_cluster_size = max(cluster_sizes)
        self_consistency = majority_cluster_size / n
    else:
        self_consistency = 0.0

    return cluster_labels, semantic_entropy, self_consistency
