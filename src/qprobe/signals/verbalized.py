"""Verbalized confidence: ask the model for a 0-100 score, invert to an error.

``confidence(x)`` in [0, 100] -> ``error = 1 - confidence/100``. Unparseable
outputs are NaN with ``failed=True`` (never a placeholder 50).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Sequence

import numpy as np

from ..numerics import resolve_device
from ..prompts import parse_verbalized_confidence, verbalized_messages

logger = logging.getLogger(__name__)

METHOD_VERBALIZED = "verbalized_confidence"


def verbalized_error(confidence_0_100: float) -> float:
    """0-100 confidence -> error score in [0, 1]; NaN stays NaN."""
    if confidence_0_100 is None or not np.isfinite(confidence_0_100):
        return float("nan")
    return float(1.0 - float(confidence_0_100) / 100.0)


def parse_confidence_text(text: str) -> Dict[str, Any]:
    """Parse one generated string into a record."""
    value, parsed = parse_verbalized_confidence(text)
    if not parsed:
        return {
            "confidence": float("nan"),
            "error": float("nan"),
            "parsed": False,
            "raw": text,
        }
    return {
        "confidence": float(value),
        "error": verbalized_error(float(value)),
        "parsed": True,
        "raw": text,
    }


def generate_verbalized_confidence(
    model: Any,
    tokenizer: Any,
    questions: Sequence[str],
    *,
    max_new_tokens: int = 48,
    batch_size: int = 4,
    device: str = "cuda:0",
    renderer: Any = None,
) -> List[Dict[str, Any]]:
    """Greedy-generate answer + confidence text for each question, then parse.

    ``renderer`` defaults to ``qprobe.models.render_prompt``; tests inject a
    stub so the parser is exercised without a model.
    """
    import torch

    if renderer is None:
        from ..models import render_prompt

        renderer = render_prompt

    device = resolve_device(device)
    prompts = [renderer(tokenizer, verbalized_messages(q)) for q in questions]
    records: List[Dict[str, Any]] = []
    for start in range(0, len(prompts), max(1, batch_size)):
        chunk = prompts[start : start + max(1, batch_size)]
        encoded = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(device)
        with torch.no_grad():
            outputs = model.generate(
                input_ids=encoded.input_ids,
                attention_mask=encoded.attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        new_tokens = outputs[:, encoded.input_ids.shape[1] :]
        n_new = int(new_tokens.shape[1])  # measured generation steps for cost accounting
        texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        for text in texts:
            record = parse_confidence_text(text)
            record["n_new_tokens"] = n_new
            records.append(record)
    return records


def score_column(records: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Error-score column with NaNs for unparseable outputs."""
    return np.asarray([record.get("error", np.nan) for record in records], dtype=float)
