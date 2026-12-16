"""P(True): one forward pass with normalized probability of True.

Prompt format: "Question / Proposed answer / Is the proposed answer: (A) True (B) False"

Oriented as error score: higher = more likely wrong.
(P(True) close to 1 means model thinks it's true; low = likely wrong.)
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import torch
from transformers import AutoTokenizer

from .prompts import build_ptrue_prompt

logger = logging.getLogger(__name__)


@torch.no_grad()
def compute_ptrue(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    questions: List[str],
    proposed_answers: List[str],
    device: torch.device = torch.device("cuda:0"),
) -> Tuple[List[float], List[float]]:
    """Compute P(True) for each question-proposed-answer pair.

    Format: "Question: {question}\nProposed answer: {proposed_answer}\nIs the proposed answer: (A) True (B) False"

    Returns:
        - ptrue_values: probability of True (0 to 1) per question
        - pfalse_values: probability of False per question
    """
    model.eval()
    ptrue_values: List[float] = []
    pfalse_values: List[float] = []

    # Build prompts
    prompts = [
        build_ptrue_prompt(q, a) for q, a in zip(questions, proposed_answers)
    ]

    # Process in batches
    batch_size = 4

    for batch_start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[batch_start : batch_start + batch_size]
        batch_end = min(batch_start + batch_size, len(prompts))
        batch_questions = questions[batch_start:batch_end]

        # Tokenize
        tokenized = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)

        input_ids = tokenized.input_ids
        attention_mask = tokenized.attention_mask

        # Forward pass
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        logits = outputs.logits  # (batch, seq_len, vocab_size)

        # We need to look at the token classification for True/False
        # The prompt ends with "(A) True (B) False"
        # We want the logit for "True" vs "False" token

        # Find the position of the decision token
        # The last few tokens should be the True/False choice
        # Let's look at the last token's logits
        last_logits = logits[:, -1, :]  # (batch, vocab_size)

        # Get vocab token IDs for "True" and "False"
        # This depends on the tokenizer; we'll use token lookup
        true_token_id = tokenizer.encode("(A) True", add_special_tokens=False)[-1]
        false_token_id = tokenizer.encode("(B) False", add_special_tokens=False)[-1]

        # Get logprobs for True and False
        true_logits = last_logits[:, true_token_id]
        false_logits = last_logits[:, false_token_id]

        # Convert to probabilities via softmax
        true_probs = torch.softmax(last_logits, dim=-1)[:, true_token_id].detach().cpu().tolist()
        false_probs = torch.softmax(last_logits, dim=-1)[:, false_token_id].detach().cpu().tolist()

        for j in range(len(batch_questions)):
            ptrue_values.append(float(true_probs[j]))
            pfalse_values.append(float(false_probs[j]))

    return ptrue_values, pfalse_values
