"""Batched greedy generation with per-token log-probability and entropy.

Per answer token ``t`` (logits ``z_t`` computed from the prefix)::

    log p_t(v) = log_softmax(z_t)[v]
    H_t        = -sum_v p_t(v) log p_t(v)

and the reported signals are the means over the generated answer tokens.
Both become ERROR scores in ``signals/entropy.py``: a lower mean log-probability
or higher entropy means more uncertainty, i.e. more likely wrong.

Hugging Face's ``generate`` does the decoding with a KV cache (one full forward
for the prompt, then one per token) and returns the per-step logits when asked,
so the statistics are exact without re-running the prefix. Left padding is
required for batched generation; the tokenizer loaded in ``qprobe.models`` sets
``padding_side="left"``. A batch is retried with half the batch size on CUDA OOM.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .numerics import check_finite, resolve_device

logger = logging.getLogger(__name__)


@dataclass
class GenerationStats:
    """One generated answer plus everything measured while producing it."""

    text: str
    token_ids: List[int] = field(default_factory=list)
    token_logprobs: List[float] = field(default_factory=list)
    token_entropies: List[float] = field(default_factory=list)
    stopped_on_eos: bool = False
    truncated_at_newline: bool = False

    @property
    def n_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def mean_logprob(self) -> float:
        if not self.token_logprobs:
            return float("nan")
        return float(sum(self.token_logprobs) / len(self.token_logprobs))

    @property
    def mean_token_entropy(self) -> float:
        if not self.token_entropies:
            return float("nan")
        return float(sum(self.token_entropies) / len(self.token_entropies))

    def to_record(self) -> Dict[str, Any]:
        return {
            "answer": self.text,
            "mean_logprob": self.mean_logprob,
            "mean_token_entropy": self.mean_token_entropy,
            "n_answer_tokens": self.n_tokens,
            "stopped_on_eos": self.stopped_on_eos,
            "truncated_at_newline": self.truncated_at_newline,
        }


def _assert_left_padding(tokenizer: Any) -> None:
    side = getattr(tokenizer, "padding_side", "right")
    if side != "left":
        raise ValueError(
            f"Batched causal generation needs tokenizer.padding_side='left' (got {side!r}); "
            "positions after the prompt would otherwise differ between batch sizes."
        )


def _is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


def to_device(encoded: Any, device: str) -> Any:
    """Move a tokenizer batch (BatchEncoding or plain dict) to ``device``."""
    if hasattr(encoded, "to"):
        return encoded.to(device)
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in encoded.items()
    }


def field(encoded: Any, name: str) -> Any:
    """Read ``input_ids``/``attention_mask`` from a BatchEncoding or a plain mapping."""
    try:
        return encoded[name]
    except (TypeError, KeyError):
        return getattr(encoded, name)


def _cut_at_newline(ids: Sequence[int], tokenizer: Any) -> int:
    """Index of the first token that introduces a newline (or ``len(ids)``)."""
    decoded = ""
    for index, token_id in enumerate(ids):
        decoded += tokenizer.decode([int(token_id)], skip_special_tokens=True)
        if "\n" in decoded:
            return index
    return len(ids)


def _decode_answer(ids: Sequence[int], tokenizer: Any, stop_at_newline: bool):
    """Decode generated token ids, optionally stopping at the first newline."""
    kept = list(ids)
    truncated = False
    if stop_at_newline:
        cut = _cut_at_newline(kept, tokenizer)
        if cut < len(kept):
            kept = kept[:cut]
            truncated = True
    text = tokenizer.decode(kept, skip_special_tokens=True).strip()
    return text, kept, truncated


def _per_token_stats(scores: Sequence[Any], generated_ids: Any, eos_id: Optional[int]):
    """Per-row ``(token_ids, logprobs, entropies, stopped_on_eos)`` from step logits."""
    import torch

    batch = int(generated_ids.shape[0])
    row_tokens: List[List[int]] = [[] for _ in range(batch)]
    row_logprobs: List[List[float]] = [[] for _ in range(batch)]
    row_entropies: List[List[float]] = [[] for _ in range(batch)]
    row_stopped: List[bool] = [False] * batch
    finished = [False] * batch

    for step, score_t in enumerate(scores):
        if step >= generated_ids.shape[1]:
            break
        logits = score_t.float()
        check_finite(logits, where="greedy generation logits")
        log_probs = torch.log_softmax(logits, dim=-1)
        entropies = -(log_probs.exp() * log_probs).sum(dim=-1)
        tokens = generated_ids[:, step]
        for row in range(batch):
            if finished[row]:
                continue
            token_id = int(tokens[row].item())
            if eos_id is not None and token_id == eos_id:
                finished[row] = True
                row_stopped[row] = True
                continue
            row_tokens[row].append(token_id)
            row_logprobs[row].append(float(log_probs[row, token_id].item()))
            row_entropies[row].append(float(entropies[row].item()))
        if all(finished):
            break
    return row_tokens, row_logprobs, row_entropies, row_stopped


def _generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    max_new_tokens: int,
    stop_at_newline: bool,
    device: str,
) -> List[GenerationStats]:
    """Greedy-decode one batch (all prompts in it are generated together)."""
    encoded = to_device(
        tokenizer(
            list(prompts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ),
        device,
    )
    input_ids = field(encoded, "input_ids")
    attention_mask = field(encoded, "attention_mask")
    input_len = int(input_ids.shape[1])

    outputs = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        output_scores=True,
        return_dict_in_generate=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    generated = outputs.sequences[:, input_len:]
    if len(outputs.scores) == 0:
        row_tokens: List[List[int]] = [[] for _ in range(len(prompts))]
        row_logprobs: List[List[float]] = [[] for _ in row_tokens]
        row_entropies: List[List[float]] = [[] for _ in row_tokens]
        row_stopped: List[bool] = [False] * len(prompts)
    else:
        row_tokens, row_logprobs, row_entropies, row_stopped = _per_token_stats(
            outputs.scores, generated, tokenizer.eos_token_id
        )

    results: List[GenerationStats] = []
    for row in range(len(prompts)):
        text, kept_ids, truncated = _decode_answer(row_tokens[row], tokenizer, stop_at_newline)
        kept = len(kept_ids)
        results.append(
            GenerationStats(
                text=text,
                token_ids=kept_ids,
                token_logprobs=row_logprobs[row][:kept],
                token_entropies=row_entropies[row][:kept],
                stopped_on_eos=row_stopped[row],
                truncated_at_newline=truncated,
            )
        )
    return results


def greedy_generate(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 24,
    batch_size: int = 8,
    stop_at_newline: bool = True,
    device: str = "cuda:0",
) -> List[GenerationStats]:
    """Greedy-generate one answer per prompt, with per-token stats.

    Returns one :class:`GenerationStats` per prompt, in input order. Raises
    :class:`~qprobe.numerics.NonFiniteError` on inf/NaN logits.
    """
    device = resolve_device(device)
    _assert_left_padding(tokenizer)
    if len(prompts) == 0:
        return []
    import torch

    results: List[Optional[GenerationStats]] = [None] * len(prompts)
    index = 0
    current_batch = max(1, int(batch_size))
    while index < len(prompts):
        chunk = prompts[index : index + current_batch]
        try:
            stats = _generate_batch(
                model,
                tokenizer,
                chunk,
                max_new_tokens=max_new_tokens,
                stop_at_newline=stop_at_newline,
                device=device,
            )
        except RuntimeError as exc:
            if _is_oom(exc) and current_batch > 1:
                current_batch = max(1, current_batch // 2)
                logger.warning("CUDA OOM; retrying with batch_size=%d", current_batch)
                try:
                    torch.cuda.empty_cache()
                except Exception:  # pragma: no cover
                    pass
                continue
            raise
        for offset, item in enumerate(stats):
            results[index + offset] = item
        index += len(chunk)
    return [item for item in results if item is not None]
