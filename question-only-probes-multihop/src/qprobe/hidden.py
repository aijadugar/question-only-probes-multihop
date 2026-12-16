"""Forward pass on prompt+answer, extract TBG and SLT hidden states.

TBG = hidden state at the last prompt token (before any answer is generated).
SLT = hidden state at the last answer token before EOS.

Configurable layer set: every 3rd layer from 40% depth to the final layer,
plus the last layer. Output as float16 .npy shards.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import torch
from transformers import AutoModelForCausalLM

logger = logging.getLogger(__name__)


def _get_target_layers(
    model: AutoModelForCausalLM,
    layer_grid_step: int = 3,
    grid_min_ratio: float = 0.4,
    grid_max_ratio: float = 1.0,
    num_total_layers: Optional[int] = None,
) -> List[int]:
    """Determine which layers to extract hidden states from.

    Returns list of layer indices.
    - Every 3rd layer from 40% depth to final, plus the last layer.
    - If num_total_layers is None, model config is used.
    """
    if num_total_layers is None:
        num_total_layers = model.config.num_hidden_layers

    min_idx = int(num_total_layers * grid_min_ratio)
    max_idx = num_total_layers

    # Every 3rd layer from min_idx to max_idx
    layers = list(range(min_idx, max_idx, layer_grid_step))

    # Ensure the last layer is included
    if num_total_layers - 1 not in layers:
        layers.append(num_total_layers - 1)

    # Sort layers
    layers = sorted(set(layers))

    logger.info(f"Selected layers for hidden state extraction: {layers}")
    return layers


@torch.no_grad()
def extract_hidden_states(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    prompts: List[str],
    answers: List[str],
    layer_indices: List[int],
    device: torch.device = torch.device("cuda:0"),
    attn_implementation: str = "sdpa",
) -> Dict[str, np.ndarray]:
    """Extract TBG and SLT hidden states for each question-answer pair.

    TBG: hidden state at the last prompt token (before generating any answer token).
    SLT: hidden state at the last answer token before EOS.

    Returns dict with keys:
        - "tbg": numpy array of shape (n_questions, n_layers, hidden_dim), float16
        - "slt": numpy array of shape (n_questions, n_layers, hidden_dim), float16
        - "layer_indices": the layer indices selected
    """
    model.eval()
    n_questions = len(prompts)
    n_layers = len(layer_indices)

    # Get hidden dim from model
    if hasattr(model, "config"):
        hidden_dim = model.config.hidden_size
    else:
        hidden_dim = 4096  # default fallback

    # Initialize arrays
    tbg = np.zeros((n_questions, n_layers, hidden_dim), dtype=np.float16)
    slt = np.zeros((n_questions, n_layers, hidden_dim), dtype=np.float16)

    # Layer index mapping for array placement
    layer_to_idx = {layer: i for i, layer in enumerate(layer_indices)}

    # Process in batches (small batches to manage memory)
    batch_size = 4

    for batch_start in range(0, n_questions, batch_size):
        batch_end = min(batch_start + batch_size, n_questions)
        batch_prompts = prompts[batch_start:batch_end]
        batch_answers = answers[batch_start:batch_end]

        for q_idx, (prompt, answer) in enumerate(zip(batch_prompts, batch_answers)):
            try:
                # Tokenize prompt + answer
                # Important: tokenize prompt separately to find the last prompt token
                prompt_tokens = tokenizer(
                    prompt, return_tensors="pt", truncation=True, max_length=2048
                ).to(device)
                answer_tokens = tokenizer(
                    answer, return_tensors="pt", truncation=True, max_length=2048
                ).to(device)

                # Full input = prompt + answer
                full_input = prompt + answer
                full_tokens = tokenizer(
                    full_input, return_tensors="pt", truncation=True, max_length=2048
                ).to(device)

                # Forward pass with output_hidden_states=True
                outputs = model(
                    input_ids=full_tokens.input_ids,
                    attention_mask=full_tokens.attention_mask,
                    output_hidden_states=True,
                )

                # hidden_states is a tuple of (hidden_state at each layer)
                # hidden_states[-1] is the last layer's hidden state
                all_hidden_states = outputs.hidden_states  # tuple of tensors

                # The prompt token count
                prompt_len = prompt_tokens.input_ids.shape[1]

                # For each selected layer, extract TBG and SLT
                for layer_idx in layer_indices:
                    layer_pos = layer_to_idx[layer_idx]
                    # Layer hidden state: shape (1, seq_len, hidden_dim)
                    layer_hidden = all_hidden_states[layer_pos]  # (1, seq_len, hidden_dim)

                    # TBG: hidden state at the LAST PROMPT token (before any answer token)
                    # This is at position prompt_len - 1 (0-indexed last prompt token)
                    if prompt_len > 0:
                        tbg_vec = layer_hidden[0, prompt_len - 1, :].cpu().numpy()
                        tbg[q_idx, layer_to_idx[layer_idx], :] = tbg_vec.astype(np.float16)

                    # SLT: hidden state at the LAST answer token before EOS
                    # Answer tokens start at position prompt_len
                    # The last answer token is at position prompt_len + answer_len - 1
                    answer_len = answer_tokens.input_ids.shape[1]
                    last_answer_token_pos = prompt_len + answer_len - 1

                    # But we need to make sure this position is within the sequence
                    if last_answer_token_pos < layer_hidden.shape[1]:
                        slt_vec = layer_hidden[0, last_answer_token_pos, :].cpu().numpy()
                        slt[q_idx, layer_to_idx[layer_idx], :] = slt_vec.astype(np.float16)
                    else:
                        # Fallback: use the last token of the combined input
                        last_pos = layer_hidden.shape[1] - 1
                        slt_vec = layer_hidden[0, last_pos, :].cpu().numpy()
                        slt[q_idx, layer_to_idx[layer_idx], :] = slt_vec.astype(np.float16)

            except Exception as e:
                logger.warning(
                    f"Failed to extract hidden states for q_idx={q_idx}: {e}"
                )
                # Fill with zeros as placeholder
                tbg[batch_start + q_idx, :, :] = 0.0
                slt[batch_start + q_idx, :, :] = 0.0

    return {
        "tbg": tbg,
        "slt": slt,
        "layer_indices": layer_indices,
    }
