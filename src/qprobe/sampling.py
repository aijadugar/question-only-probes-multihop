"""N sampled answers per question (T=1.0, top-p=0.9, top-k=50).

Each question gets ``n_samples`` draws. The draws are produced by expanding every
prompt ``n_samples`` times and calling Hugging Face's ``generate`` once per batch,
so the work is KV-cached and the RNG order is deterministic for a fixed seed.
Sampling is intentionally *not* greedy: these answers feed semantic entropy and
self-consistency, never the correctness label.
"""

from __future__ import annotations

import logging
from typing import Any, List, Sequence

from .generate import _assert_left_padding, _is_oom, field, to_device
from .numerics import resolve_device

logger = logging.getLogger(__name__)


def _sample_batch(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    n_samples: int,
    temperature: float,
    top_p: float,
    top_k: int,
    max_new_tokens: int,
    device: str,
) -> tuple[List[List[str]], int, int]:
    """Sample ``n_samples`` answers per prompt; return texts, steps, generated tokens."""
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
    base_ids = field(encoded, "input_ids").repeat_interleave(n_samples, dim=0)
    base_mask = field(encoded, "attention_mask").repeat_interleave(n_samples, dim=0)
    input_len = int(base_ids.shape[1])

    outputs = model.generate(
        input_ids=base_ids,
        attention_mask=base_mask,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=max(temperature, 1e-6),
        top_p=top_p,
        top_k=int(top_k) if top_k and top_k > 0 else 0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    sequences = getattr(outputs, "sequences", outputs)
    generated = sequences[:, input_len:]
    steps = int(generated.shape[1])
    texts: List[str] = []
    n_tokens = 0
    for row in range(generated.shape[0]):
        ids = [int(x) for x in generated[row].tolist()]
        if tokenizer.eos_token_id is not None and tokenizer.eos_token_id in ids:
            ids = ids[: ids.index(tokenizer.eos_token_id)]
        n_tokens += len(ids)
        text = tokenizer.decode(ids, skip_special_tokens=True).strip()
        texts.append(text.split("\n", 1)[0].strip())
    grouped = [texts[i * n_samples : (i + 1) * n_samples] for i in range(len(prompts))]
    return grouped, steps, n_tokens


def sample_answers(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    n_samples: int = 10,
    temperature: float = 1.0,
    top_p: float = 0.9,
    top_k: int = 50,
    max_new_tokens: int = 24,
    batch_size: int = 4,
    device: str = "cuda:0",
    seed: int = 42,
    stats: dict | None = None,
) -> List[List[str]]:
    """Return ``samples[question][sample]`` answer strings.

    Deterministic for a fixed ``seed`` and prompt order. OOM halves the prompt
    batch size rather than failing the run.

    ``stats``, when given, is filled with the measured ``forward_passes`` and
    ``generated_tokens`` so the cost tracker never has to estimate them.
    """
    import torch

    device = resolve_device(device)
    _assert_left_padding(tokenizer)
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    if not prompts:
        return []

    torch.manual_seed(int(seed) & 0x7FFFFFFF)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed) & 0x7FFFFFFF)

    results: List[List[str]] = []
    total_steps = 0
    total_tokens = 0
    index = 0
    current_batch = max(1, int(batch_size))
    while index < len(prompts):
        chunk = prompts[index : index + current_batch]
        try:
            sampled, steps, batch_tokens = _sample_batch(
                model,
                tokenizer,
                chunk,
                n_samples=n_samples,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_new_tokens=max_new_tokens,
                device=device,
            )
        except RuntimeError as exc:
            if _is_oom(exc) and current_batch > 1:
                current_batch = max(1, current_batch // 2)
                logger.warning("CUDA OOM; retrying sampling with batch_size=%d", current_batch)
                try:
                    torch.cuda.empty_cache()
                except Exception:  # pragma: no cover
                    pass
                continue
            raise
        results.extend(sampled)
        total_steps += steps * len(chunk) * n_samples
        total_tokens += batch_tokens
        index += len(chunk)
    if stats is not None:
        stats["forward_passes"] = int(total_steps)
        stats["generated_tokens"] = int(total_tokens)
    return results
