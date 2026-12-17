"""Model loading, device placement, and prompt rendering.

T4 constraints: T4 has NO native bfloat16, so weights load in float16 with
``attn_implementation="sdpa"``; no flash-attn and no bitsandbytes. The LLM goes
on ``cuda:0`` and the NLI model on ``cuda:1`` when two GPUs exist, with a
graceful fall back to one GPU then CPU.

Nothing here is imported by the light modules (config/utils/metrics/labels/
splits); only the pipeline touches this module.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

#: dtype string -> torch dtype name; kept as strings so torch stays lazy.
ALLOWED_DTYPES = ("float16", "float32", "bfloat16")


def load_model_registry(path: Path | str | None = None) -> Dict[str, Dict[str, Any]]:
    """Read ``configs/models.yaml`` -> ``{registry_name: spec}``."""
    import yaml

    from qprobe.config import REPO_ROOT

    config_path = Path(path) if path is not None else REPO_ROOT / "configs" / "models.yaml"
    with open(config_path, "r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    models = payload.get("models")
    if not isinstance(models, dict):
        raise ValueError(f"{config_path}: expected a 'models:' mapping")
    return models


def resolve_model_id(name_or_id: str, registry: Dict[str, Dict[str, Any]] | None = None) -> str:
    """Resolve a registry key (``qwen25_3b``) to a Hugging Face id.

    A value containing ``/`` is treated as an already-resolved hub id.
    """
    if "/" in name_or_id:
        return name_or_id
    registry = registry if registry is not None else load_model_registry()
    if name_or_id not in registry:
        raise KeyError(
            f"Unknown model {name_or_id!r}; known registry keys: {sorted(registry)} "
            "or pass a full Hugging Face id (org/name)."
        )
    return str(registry[name_or_id]["huggingface_id"])


def model_is_gated(name_or_id: str, registry: Dict[str, Dict[str, Any]] | None = None) -> bool:
    """Whether the registry marks a model as gated (needs HF_TOKEN)."""
    if "/" in name_or_id:
        registry = registry if registry is not None else load_model_registry()
        for spec in registry.values():
            if spec.get("huggingface_id") == name_or_id:
                return bool(spec.get("gated", False))
        return False
    registry = registry if registry is not None else load_model_registry()
    return bool(registry.get(name_or_id, {}).get("gated", False))


def select_devices(
    preferred_llm: str = "cuda:0",
    preferred_nli: str = "cuda:1",
) -> Dict[str, str]:
    """Pick LLM / NLI devices for the current machine.

    * >= 2 GPUs: LLM on ``preferred_llm``, NLI on ``preferred_nli``;
    * 1 GPU: both on ``cuda:0``;
    * 0 GPUs: both on ``cpu``.
    """
    try:
        import torch
    except ImportError:  # pragma: no cover
        return {"llm": "cpu", "nli": "cpu", "n_gpus": 0}

    if not torch.cuda.is_available():
        return {"llm": "cpu", "nli": "cpu", "n_gpus": 0}
    count = torch.cuda.device_count()
    if count == 1:
        return {"llm": "cuda:0", "nli": "cuda:0", "n_gpus": 1}
    return {"llm": preferred_llm, "nli": preferred_nli, "n_gpus": count}


def dtype_kwarg_for(torch_dtype: Any, major: Optional[int] = None) -> Dict[str, Any]:
    """``from_pretrained`` dtype keyword for the installed transformers version.

    transformers>=5 renamed ``torch_dtype`` to ``dtype``; 4.x silently ignores an
    unknown ``dtype`` and would load float32 weights on a T4, so the choice is
    made explicitly from the major version.
    """
    if major is None:
        try:
            import transformers

            major = int(str(transformers.__version__).split(".")[0])
        except Exception:  # pragma: no cover
            major = 4
    return {"dtype": torch_dtype} if major >= 5 else {"torch_dtype": torch_dtype}


def safe_model_load(
    model_id: str,
    dtype: str = "float16",
    device: str = "cuda:0",
    attn_implementation: str = "sdpa",
    trust_remote_code: bool = False,
) -> Tuple[Any, Any]:
    """Load a causal LM + tokenizer (left padding) and move it to ``device``.

    On CPU ``float16`` matmuls are not implemented for every kernel, so the
    dtype is downgraded to float32 there (logged), leaving GPU behaviour exact.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dtype not in ALLOWED_DTYPES:
        raise ValueError(f"dtype must be one of {ALLOWED_DTYPES}, got {dtype!r}")
    if device.startswith("cpu") and dtype == "float16":
        logger.warning("CPU device does not support float16 matmuls here; loading float32")
        dtype = "float32"

    torch_dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[
        dtype
    ]

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, padding_side="left")
    except Exception as exc:
        raise RuntimeError(f"Failed to load tokenizer for {model_id}: {exc}") from exc
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype_kwarg = dtype_kwarg_for(torch_dtype)

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            attn_implementation=attn_implementation,
            trust_remote_code=trust_remote_code,
            **dtype_kwarg,
        )
        model.to(device)
        model.eval()
    except Exception as exc:
        raise RuntimeError(f"Failed to load model {model_id} on {device}: {exc}") from exc

    logger.info("Loaded %s on %s (dtype=%s, attn=%s)", model_id, device, dtype, attn_implementation)
    return model, tokenizer


def is_gated_error(exc: BaseException) -> bool:
    """True when a load failure is the 'gated repo / no token' class of error."""
    text = str(exc).lower()
    return any(
        marker in text
        for marker in ("gated", "401", "403", "authentication", "access to model", "token")
    )


def render_prompt(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    """Render chat messages with the tokenizer's template, adding the assistant header.

    ``add_generation_prompt=True`` is what makes the returned string end with
    the assistant-turn header -- i.e. exactly what the model has seen before
    its first answer token, which is where TBG is read.
    """
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception as exc:  # tokenizer without a template
        logger.debug("apply_chat_template failed (%s); using plain-text fallback", exc)
        if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
            raise
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = "\n\n".join(m["content"] for m in messages if m["role"] == "user")
        return f"{system}\n\n{user}\n"


def render_many(tokenizer: Any, batch_messages: List[List[Dict[str, str]]]) -> List[str]:
    """Render a batch of message lists."""
    return [render_prompt(tokenizer, messages) for messages in batch_messages]


def hidden_size(model: Any) -> int:
    """Hidden width of a causal LM."""
    config = getattr(model, "config", None)
    size = getattr(config, "hidden_size", None) or getattr(config, "n_embd", None)
    if size is None:
        raise AttributeError("Model config exposes neither hidden_size nor n_embd")
    return int(size)


def num_layers(model: Any) -> int:
    """Number of transformer blocks in a causal LM."""
    config = getattr(model, "config", None)
    for attribute in ("num_hidden_layers", "n_layer", "num_layers"):
        value = getattr(config, attribute, None)
        if value is not None:
            return int(value)
    raise AttributeError("Model config exposes no layer-count attribute")


def find_lora_base(model_id: str) -> str:
    """Compatibility helper: return the id unchanged (no adapters used)."""
    return model_id


def warmup_model(model: Any, tokenizer: Any, device: str) -> None:
    """One tiny forward pass so the first timed batch is not a CUDA warm-up."""
    import torch

    with torch.no_grad():
        batch = tokenizer(["Warm-up prompt."], return_tensors="pt").to(device)
        model(**batch)


def model_summary(model_id: str, model: Any) -> Dict[str, Any]:
    """Small dict for the manifest."""
    parameters = sum(p.numel() for p in model.parameters())
    return {
        "model_id": model_id,
        "n_parameters": int(parameters),
        "n_layers": num_layers(model),
        "hidden_size": hidden_size(model),
        "dtype": str(next(model.parameters()).dtype),
    }
