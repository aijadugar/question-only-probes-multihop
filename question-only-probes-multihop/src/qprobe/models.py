"""Load LLM + tokenizer (fp16, device placement) and chat prompt building.

T4 has NO native bfloat16: load in float16, use attn_implementation="sdpa",
no flash-attn, no bitsandbytes unless a fallback is needed.
"""

from __future__ import annotations

import logging
from typing import Any, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


def safe_model_load(
    model_id: str,
    dtype: str = "float16",
    device: str = "cuda:0",
    attn_implementation: str = "sdpa",
) -> Tuple[Any, Any]:
    """Attempt to load a model with fallback logic.

    Returns (model, tokenizer).
    T4: load in float16, sdpa attention.
    """
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id, use_fast=True, padding_side="left"
        )
    except Exception as e:
        raise RuntimeError(f"Failed to load tokenizer for {model_id}: {e}")

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            attn_implementation=attn_implementation,
            device_map=None,  # we'll .to() manually
        )
        model.to(device)
        logger.info(f"Model {model_id} loaded on {device} with dtype={dtype}")
        return model, tokenizer
    except Exception as e:
        raise RuntimeError(f"Failed to load model {model_id}: {e}")


def get_device() -> torch.device:
    """Return the best available device, preferring cuda:0."""
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def move_to_device(
    obj: Any, device: torch.device
) -> Any:
    """Move tensor/module to device recursively."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    elif isinstance(obj, torch.nn.Module):
        return obj.to(device)
    return obj


def build_chat_prompt(
    system: str,
    user: str,
    template_name: str = "default",
) -> str:
    """Build a chat prompt using the model's template.

    Supported templates: "qwen2", "phi-3", "llama-3", "default".
    """
    template_name = template_name.lower()

    if template_name == "qwen2":
        # Qwen2 chat template
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        # Use tokenizer chat template if available
        if hasattr(tokenizer := None, "apply_chat_template"):  # placeholder
            pass
        # Manual format for Qwen2
        prompt = "<|system|>\n" + system + "<|end|>\n"
        prompt += "<|user|>\n" + user + "<|end|>\n"
        prompt += "<|assistant|>\n"
        return prompt

    elif template_name == "phi-3":
        # Phi-3 chat template
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False)
        return prompt

    elif template_name == "llama-3":
        # Llama 3 chat template
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False)
        return prompt

    else:
        # Default: simple format
        return f"{system}\n\nUser: {user}\nAssistant:"


def build_closed_book_prompt(
    question: str,
    few_shot: bool = True,
    template_name: str = "qwen2",
) -> str:
    """Build closed-book answer prompt.

    System: ask for shortest possible answer (a few words, no explanation).
    2-3 fixed few-shot examples NOT from any dataset used.
    """
    system = """You are a helpful assistant. Answer the user's question with the 
shortest possible answer—a few words only. No explanation, no reasoning, 
just the answer."""

    # Fixed few-shot examples (not from any dataset used in this project)
    few_shot_examples = [
        ("What is the capital of France? ", "Paris"),
        ("Who wrote 'Romeo and Juliet'? ", "William Shakespeare"),
        ("What is the largest planet in our solar system? ", "Jupiter"),
    ]

    user_prompt = f"Question: {question}\nAnswer:"

    if few_shot:
        # Insert few-shot examples
        prompt_parts = [system]
        for q, a in few_shot_examples:
            prompt_parts.append(f"Question: {q}\nAnswer: {a}")
        prompt_parts.append(user_prompt)
        prompt = "\n\n".join(prompt_parts)
    else:
        prompt = f"{system}\n\n{user_prompt}"

    return prompt
