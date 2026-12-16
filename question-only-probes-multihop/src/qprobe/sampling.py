"""N sampled answers per question (T=1.0, top_p=0.9, top_k=50).

Provides batched sampling with deterministic seeding for reproducibility.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np
import torch
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


@torch.no_grad()
def sample_answers(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    prompts: List[str],
    n_samples: int = 10,
    temperature: float = 1.0,
    top_p: float = 0.9,
    top_k: int = 50,
    max_new_tokens: int = 24,
    batch_size: int = 4,
    device: torch.device = torch.device("cuda:0"),
    seed: int = 42,
) -> List[List[str]]:
    """Generate N sampled answers per question.

    Uses temperature scaling, top-p nucleus sampling, and top-k filtering.
    Deterministic with fixed seed.

    Returns list of lists: samples[question_idx][sample_idx] = answer text
    """
    rng = np.random.default_rng(seed)
    model.eval()

    all_samples: List[List[str]] = []

    for batch_start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[batch_start : batch_start + batch_size]
        batch_size_actual = len(batch_prompts)

        # Tokenize prompts
        tokenized = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(device)

        input_ids = tokenized.input_ids
        attention_mask = tokenized.attention_mask

        batch_samples: List[List[str]] = []

        for q_idx in range(batch_size_actual):
            q_input_ids = input_ids[q_idx:q_idx+1]
            q_attention_mask = attention_mask[q_idx:q_idx+1]

            # Generate n_samples for this question using top-p/top-k sampling
            question_samples: List[str] = []

            # We'll generate one answer at a time with different seeds
            for sample_idx in range(n_samples):
                # Set seed for this sample (deterministic but varied)
                sample_seed = int(seed * 10000 + batch_start + q_idx * n_samples + sample_idx)
                g = torch.Generator(device=device)
                g.manual_seed(sample_seed)

                # Generate with temperature and top-p/top-k
                generated_ids = q_input_ids.clone()
                current_attention_mask = q_attention_mask.clone()

                for _ in range(max_new_tokens):
                    outputs = model(
                        input_ids=generated_ids,
                        attention_mask=current_attention_mask,
                    )

                    logits = outputs.logits[:, -1, :] / temperature

                    # Top-k filtering
                    if top_k > 0:
                        # Remove tokens with lowest logits, keep top k
                        top_logits, _ = torch.topk(logits, top_k, dim=-1)
                        logits = torch.where(
                            logits < top_logits[:, -1:, :],
                            torch.full_like(logits, -float("inf")),
                            logits,
                        )

                    # Top-p (nucleus) filtering
                    if top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

                        # Remove tokens with cumulative probability > top_p
                        sorted_indices_to_remove = cumulative_probs > top_p
                        # Keep at least the top token
                        if sorted_indices_to_remove.shape[-1] > 0:
                            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                            sorted_indices_to_remove[..., 0] = False

                        # scatter back to original indices
                        indices_to_remove = sorted_indices_to_remove.scatter(
                            -1, sorted_indices, sorted_indices_to_remove
                        )
                        logits = logits.masked_fill(indices_to_remove, -float("inf"))

                    # Sample from distribution
                    probs = torch.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1, generator=g).squeeze(-1)

                    # Check for EOS
                    if tokenizer.eos_token_id is not None and next_token.item() == tokenizer.eos_token_id:
                        break

                    # Append token
                    generated_ids = torch.cat([generated_ids, next_token.unsqueeze(-1)], dim=-1)
                    current_attention_mask = torch.cat(
                        [current_attention_mask, torch.ones_like(next_token).unsqueeze(-1)],
                        dim=-1,
                    )

                # Decode the generated answer
                # Remove the input prompt tokens
                generated_text = tokenizer.decode(
                    generated_ids[0, q_input_ids.shape[1]:], skip_special_tokens=True
                )

                # Stop at newline
                newline_idx = generated_text.find("\n")
                if newline_idx >= 0:
                    generated_text = generated_text[:newline_idx]

                question_samples.append(generated_text.strip())

            batch_samples.append(question_samples)

        all_samples.extend(batch_samples)

    return all_samples
