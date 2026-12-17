"""TBG and SLT hidden-state extraction.

Definitions (the whole "question-only" claim rests on the first one):

* **TBG** -- hidden state at the **last prompt token**, i.e. the last token of
  the fully templated prompt *including* the assistant-turn header, before any
  answer token exists. Causal attention makes this vector independent of the
  answer, so a probe on it is a question-only probe.
* **SLT** -- hidden state at the **last answer token before EOS**.

Token ids are always built as ``prompt_ids + answer_ids`` (never by
re-tokenizing the concatenated string), so BPE boundary merges cannot shift
positions. ``answer_ids`` may be passed as raw generated token ids, which is
what the pipeline does.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from .numerics import NonFiniteError, check_finite, resolve_device

logger = logging.getLogger(__name__)

AnswerInput = Union[str, Sequence[int]]


def selected_layers(
    num_total_layers: int,
    *,
    layer_grid_step: int = 3,
    grid_min_ratio: float = 0.4,
    grid_max_ratio: float = 1.0,
    explicit: Optional[Sequence[int]] = None,
) -> List[int]:
    """0-based layer indices to extract.

    Default grid: every ``layer_grid_step``-th layer from
    ``floor(num_total_layers * grid_min_ratio)`` to ``grid_max_ratio``, always
    including the final layer. ``explicit`` overrides the grid entirely.
    """
    if num_total_layers <= 0:
        raise ValueError(f"num_total_layers must be positive, got {num_total_layers}")
    if explicit is not None:
        layers = sorted({int(x) for x in explicit})
        if layers and (layers[0] < 0 or layers[-1] >= num_total_layers):
            raise ValueError(
                f"Explicit layers {layers} out of range for {num_total_layers} layers"
            )
        return layers

    start = int(num_total_layers * grid_min_ratio)
    stop = max(start + 1, int(np.ceil(num_total_layers * grid_max_ratio)))
    layers = list(range(start, min(stop, num_total_layers), max(1, layer_grid_step)))
    if num_total_layers - 1 not in layers:
        layers.append(num_total_layers - 1)
    return sorted({layer for layer in layers if 0 <= layer < num_total_layers})


def _tokenize_no_specials(tokenizer: Any, text: str) -> List[int]:
    """Token ids of ``text`` without adding BOS/EOS (chat templates carry them)."""
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def answer_token_ids(tokenizer: Any, answer: AnswerInput) -> List[int]:
    """Answer ids: raw generated ids when given, else a no-specials tokenization."""
    if isinstance(answer, str):
        return _tokenize_no_specials(tokenizer, answer)
    return [int(x) for x in answer]


def build_sequence(
    tokenizer: Any, prompt: str, answer: AnswerInput
) -> Dict[str, object]:
    """Build ``prompt_ids + answer_ids`` and the two read positions.

    Returns a dict with ``input_ids`` (combined), ``prompt_len``,
    ``answer_len``, ``tbg_pos`` and ``slt_pos`` (0-based, unpadded).
    """
    prompt_ids = _tokenize_no_specials(tokenizer, prompt)
    ans_ids = answer_token_ids(tokenizer, answer)
    if not prompt_ids:
        raise ValueError("Prompt tokenized to zero tokens; TBG would be undefined.")
    combined = prompt_ids + ans_ids
    return {
        "prompt_ids": prompt_ids,
        "answer_ids": ans_ids,
        "input_ids": combined,
        "prompt_len": len(prompt_ids),
        "answer_len": len(ans_ids),
        "tbg_pos": len(prompt_ids) - 1,
        "slt_pos": len(combined) - 1 if ans_ids else None,
    }


def _layer_tensor_index(layer_index: int, n_hidden_states: int) -> int:
    """Map a 0-based block index to its index in ``outputs.hidden_states``.

    ``hidden_states[0]`` is the embedding output, so block ``l`` is at ``l+1``.
    """
    index = layer_index + 1
    if index >= n_hidden_states:
        raise IndexError(
            f"Layer {layer_index} needs hidden_states[{index}], but the model "
            f"returned {n_hidden_states} states."
        )
    return index


@torch.no_grad()
def extract_hidden_states(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    answers: Sequence[AnswerInput],
    layers: Sequence[int],
    *,
    device: str = "cuda:0",
    batch_size: int = 4,
    pad_token_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Extract TBG and SLT for every (prompt, answer) pair.

    Returns ``{"tbg": (n, n_layers, d), "slt": (n, n_layers, d),
    "layers": [...], "has_slt": (n,)}`` as float32 numpy arrays. Rows whose
    answer is empty get an all-NaN SLT and ``has_slt=False`` -- never zeros.
    """
    device = resolve_device(device)
    if len(prompts) != len(answers):
        raise ValueError(
            f"prompts ({len(prompts)}) and answers ({len(answers)}) must have equal length"
        )
    model.eval()
    n = len(prompts)
    layer_list = list(layers)
    hidden_dim = int(model.config.hidden_size)
    tbg = np.full((n, len(layer_list), hidden_dim), np.nan, dtype=np.float32)
    slt = np.full((n, len(layer_list), hidden_dim), np.nan, dtype=np.float32)
    has_slt = np.zeros(n, dtype=bool)

    if pad_token_id is None:
        pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        raise ValueError("Tokenizer has no pad token; set tokenizer.pad_token before extraction.")

    prepared = [build_sequence(tokenizer, p, a) for p, a in zip(prompts, answers, strict=True)]

    for start in range(0, n, max(1, batch_size)):
        chunk = prepared[start : start + max(1, batch_size)]
        max_len = max(len(item["input_ids"]) for item in chunk)  # type: ignore[arg-type]
        input_ids = torch.full((len(chunk), max_len), pad_token_id, dtype=torch.long, device=device)
        attention = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for row, item in enumerate(chunk):
            ids = list(item["input_ids"])  # type: ignore[arg-type]
            offset = max_len - len(ids)  # left padding
            input_ids[row, offset:] = torch.tensor(ids, dtype=torch.long, device=device)
            attention[row, offset:] = 1

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention,
            output_hidden_states=True,
            use_cache=False,
        )
        hidden_states = outputs.hidden_states

        for row, item in enumerate(chunk):
            real_len = len(item["input_ids"])  # type: ignore[arg-type]
            offset = max_len - real_len
            tbg_abs = offset + int(item["tbg_pos"])  # type: ignore[arg-type]
            for layer_slot, layer_index in enumerate(layer_list):
                tensor = hidden_states[_layer_tensor_index(layer_index, len(hidden_states))]
                vector = tensor[row, tbg_abs, :].float()
                check_finite(vector, where=f"TBG hidden state (layer {layer_index})")
                tbg[start + row, layer_slot, :] = vector.cpu().numpy()

            slt_pos = item["slt_pos"]
            if slt_pos is None:
                continue  # empty answer -> SLT stays NaN
            slt_abs = offset + int(slt_pos)  # type: ignore[arg-type]
            for layer_slot, layer_index in enumerate(layer_list):
                tensor = hidden_states[_layer_tensor_index(layer_index, len(hidden_states))]
                vector = tensor[row, slt_abs, :].float()
                check_finite(vector, where=f"SLT hidden state (layer {layer_index})")
                slt[start + row, layer_slot, :] = vector.cpu().numpy()
            has_slt[start + row] = True

    return {"tbg": tbg, "slt": slt, "layers": layer_list, "has_slt": has_slt}


@torch.no_grad()
def extract_tbg_only(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    layers: Sequence[int],
    *,
    device: str = "cuda:0",
    batch_size: int = 4,
) -> np.ndarray:
    """TBG from the prompt alone (no answer), shape ``(n, n_layers, d)``.

    Under causal attention this is identical to the TBG returned by
    :func:`extract_hidden_states` for any answer -- the property under test.
    """
    device = resolve_device(device)
    model.eval()
    hidden_dim = int(model.config.hidden_size)
    out = np.full((len(prompts), len(list(layers)), hidden_dim), np.nan, dtype=np.float32)
    layer_list = list(layers)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("Tokenizer has no pad token; set tokenizer.pad_token before extraction.")

    prepared = [_tokenize_no_specials(tokenizer, prompt) for prompt in prompts]
    for start in range(0, len(prepared), max(1, batch_size)):
        chunk = prepared[start : start + max(1, batch_size)]
        max_len = max(len(ids) for ids in chunk)
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        attention = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for row, ids in enumerate(chunk):
            offset = max_len - len(ids)
            input_ids[row, offset:] = torch.tensor(ids, dtype=torch.long, device=device)
            attention[row, offset:] = 1
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention,
            output_hidden_states=True,
            use_cache=False,
        )
        hidden_states = outputs.hidden_states
        for row, _ids in enumerate(chunk):
            abs_pos = max_len - 1  # last real token (left padding)
            for layer_slot, layer_index in enumerate(layer_list):
                tensor = hidden_states[_layer_tensor_index(layer_index, len(hidden_states))]
                vector = tensor[row, abs_pos, :].float()
                check_finite(vector, where=f"TBG hidden state (layer {layer_index})")
                out[start + row, layer_slot, :] = vector.cpu().numpy()
    return out


def save_hidden(path: Any, array: np.ndarray) -> None:
    """Save an extraction array as a float16 ``.npy`` shard (CLAUDE.md layout)."""
    if not np.isfinite(np.asarray(array, dtype=np.float32)).all():
        raise NonFiniteError("hidden-state shard", detail="refusing to write NaN features to disk")
    np.save(path, np.asarray(array, dtype=np.float16))
