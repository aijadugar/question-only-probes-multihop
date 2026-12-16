"""Verbalized confidence generation + parsing (Tian et al. style).

Oriented as error score: higher = more likely wrong.
(Lower confidence = more likely wrong, so we negate/ invert as needed.)
"""

from __future__ import annotations

import logging
from typing import List, Tuple

from .prompts import build_verbalized_confidence_prompt, parse_verbalized_confidence

logger = logging.getLogger(__name__)


@torch.no_grad()
def generate_verbalized_confidence(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    questions: List[str],
    max_new_tokens: int = 128,
    device: torch.device = torch.device("cuda:0"),
) -> Tuple[List[Optional[int]], List[bool]]:
    """Generate verbalized confidence for each question.

    Asks model to provide confidence 0-100.
    Returns (confidences, parse_success_flags).
    Unparseable -> confidence 50 and flag=True.
    """
    model.eval()
    confidences: List[Optional[int]] = []
    parse_flags: List[bool] = []

    # Build prompts for all questions
    prompts = [
        build_verbalized_confidence_prompt(q) for q in questions
    ]

    # Generate in batches
    batch_size = 4

    for batch_start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[batch_start : batch_start + batch_size]
        batch_questions_idx = range(
            batch_start, min(batch_start + batch_size, len(questions))
        )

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

        # Generate
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=0.0,  # greedy for confidence rating
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

        # Decode
        generated_texts = tokenizer.batch_decode(
            outputs, skip_special_tokens=True
        )

        for j, text in enumerate(generated_texts):
            confidence, parse_success = parse_verbalized_confidence(text)
            if parse_success:
                confidences.append(confidence)
            else:
                confidences.append(50)  # default on failure
            parse_flags.append(parse_success)

    return confidences, parse_flags
