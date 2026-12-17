"""TBG / SLT correctness against a real (tiny) HF model. Integration marker.

These tests download ``hf-internal-testing/tiny-random-LlamaForCausalLM`` (a few
MB) and are skipped when the Hub is unreachable. Run with::

    python -m pytest -m integration
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from qprobe.hidden import (
    build_sequence,
    extract_hidden_states,
    extract_tbg_only,
    selected_layers,
)
from qprobe.models import render_prompt
from qprobe.prompts import closed_book_messages

pytestmark = pytest.mark.integration


def make_prompt(tokenizer, question: str = "What is the capital of France?") -> str:
    return render_prompt(tokenizer, closed_book_messages(question, few_shot=False))


def test_selected_layers_includes_the_final_layer():
    layers = selected_layers(28, layer_grid_step=3, grid_min_ratio=0.4)
    assert layers[-1] == 27
    assert 11 in layers
    assert selected_layers(2) == [0, 1]
    assert selected_layers(4, explicit=[2, 0]) == [0, 2]
    with pytest.raises(ValueError):
        selected_layers(4, explicit=[9])


def test_build_sequence_is_strict_concatenation(tiny_model):
    _, tokenizer = tiny_model
    prompt = make_prompt(tokenizer)
    sequence = build_sequence(tokenizer, prompt, "Paris")
    assert sequence["input_ids"] == sequence["prompt_ids"] + sequence["answer_ids"]  # type: ignore[operator]
    assert sequence["tbg_pos"] == len(sequence["prompt_ids"]) - 1  # type: ignore[arg-type]
    assert sequence["slt_pos"] == len(sequence["input_ids"]) - 1  # type: ignore[arg-type]
    # raw generated token ids are used verbatim when supplied
    raw = build_sequence(tokenizer, prompt, [42, 43, 44])
    assert raw["answer_ids"] == [42, 43, 44]
    # re-tokenizing the joined string is NOT the same as concatenating ids
    # (the tiny Llama tokenizer splits "Answer:Paris" differently); this is
    # exactly the boundary-merge bug the implementation avoids.
    joint = tokenizer(prompt + "Paris", add_special_tokens=False)["input_ids"]
    assert joint != sequence["input_ids"]


def test_tbg_is_identical_for_different_answers(tiny_model):
    model, tokenizer = tiny_model
    prompt = make_prompt(tokenizer)
    layers = selected_layers(model.config.num_hidden_layers)
    result = extract_hidden_states(
        model,
        tokenizer,
        [prompt, prompt],
        ["Paris", "A much longer and completely different answer, with punctuation!"],
        layers,
        device="cpu",
        batch_size=1,
    )
    assert np.allclose(result["tbg"][0], result["tbg"][1], atol=1e-5)
    assert not np.allclose(result["slt"][0], result["slt"][1], atol=1e-5)


def test_tbg_from_a_padded_batch_equals_batch_size_one(tiny_model):
    model, tokenizer = tiny_model
    prompts = [
        make_prompt(tokenizer, "Short?"),
        make_prompt(tokenizer, "A considerably longer question to force padding in the batch?"),
        make_prompt(tokenizer, "Medium length question here?"),
    ]
    layers = selected_layers(model.config.num_hidden_layers)
    batched = extract_tbg_only(model, tokenizer, prompts, layers, device="cpu", batch_size=3)
    single = extract_tbg_only(model, tokenizer, prompts, layers, device="cpu", batch_size=1)
    assert np.allclose(batched, single, atol=1e-5)


def test_tbg_is_the_last_token_of_the_templated_prompt(tiny_model):
    model, tokenizer = tiny_model
    prompt = make_prompt(tokenizer)
    layers = selected_layers(model.config.num_hidden_layers)

    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        manual = model(
            input_ids=torch.tensor([prompt_ids]), output_hidden_states=True, use_cache=False
        ).hidden_states

    result = extract_tbg_only(model, tokenizer, [prompt], layers, device="cpu", batch_size=1)
    for slot, layer in enumerate(layers):
        expected = manual[layer + 1][0, -1, :].float().numpy()
        assert np.allclose(result[0, slot], expected, atol=1e-5), f"layer {layer}"

    # the prompt really does end with the assistant header
    assert prompt.rstrip().endswith("[/INST]") or prompt.rstrip().endswith("<|assistant|>")


def test_tbg_does_not_depend_on_the_answer_path(tiny_model):
    """TBG from prompt+answer must equal TBG from the prompt alone."""
    model, tokenizer = tiny_model
    prompt = make_prompt(tokenizer)
    layers = selected_layers(model.config.num_hidden_layers)
    both = extract_hidden_states(
        model, tokenizer, [prompt], ["Paris"], layers, device="cpu", batch_size=1
    )
    alone = extract_tbg_only(model, tokenizer, [prompt], layers, device="cpu", batch_size=1)
    assert np.allclose(both["tbg"][0], alone[0], atol=1e-5)


def test_slt_is_the_last_answer_token_before_eos(tiny_model):
    model, tokenizer = tiny_model
    prompt = make_prompt(tokenizer)
    layers = selected_layers(model.config.num_hidden_layers)
    answer_ids = tokenizer("Paris", add_special_tokens=False)["input_ids"]

    result = extract_hidden_states(
        model, tokenizer, [prompt], [answer_ids], layers, device="cpu", batch_size=1
    )
    sequence = build_sequence(tokenizer, prompt, answer_ids)
    with torch.no_grad():
        manual = model(
            input_ids=torch.tensor([sequence["input_ids"]]),
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states
    last_answer_pos = len(sequence["input_ids"]) - 1
    for slot, layer in enumerate(layers):
        expected = manual[layer + 1][0, last_answer_pos, :].float().numpy()
        assert np.allclose(result["slt"][0, slot], expected, atol=1e-5), f"layer {layer}"


def test_empty_answer_yields_nan_slt_not_zeros(tiny_model):
    model, tokenizer = tiny_model
    prompt = make_prompt(tokenizer)
    layers = selected_layers(model.config.num_hidden_layers)
    result = extract_hidden_states(
        model, tokenizer, [prompt], [""], layers, device="cpu", batch_size=1
    )
    assert not bool(result["has_slt"][0])
    assert np.isnan(result["slt"][0]).all()
    assert np.isfinite(result["tbg"][0]).all()


def test_greedy_generation_runs_on_the_tiny_model(tiny_model):
    from qprobe.generate import greedy_generate

    model, tokenizer = tiny_model
    stats = greedy_generate(
        model, tokenizer, [make_prompt(tokenizer)], max_new_tokens=4, batch_size=1, device="cpu"
    )
    assert len(stats) == 1
    assert stats[0].n_tokens <= 4
    assert all(lp <= 0 for lp in stats[0].token_logprobs)
    assert all(ent >= 0 for ent in stats[0].token_entropies)
