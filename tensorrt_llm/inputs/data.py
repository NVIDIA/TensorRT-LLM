# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapt from
# https://github.com/vllm-project/vllm/blob/2e33fe419186c65a18da6668972d61d7bbc31564/vllm/inputs/data.py
from typing import Any, Dict, List, Union, overload

import torch
from typing_extensions import NotRequired, TypedDict


class TextPrompt(TypedDict):
    """Schema for a text prompt."""

    prompt: str
    """The input text to be tokenized before passing to the model."""

    multi_modal_data: NotRequired[Dict[str, Any]]
    """
    Optional multi-modal data to pass to the model,
    if the model supports it.
    """

    multi_modal_uuids: NotRequired[Dict[str, List[Any]]]
    """
    Optional user-provided UUIDs for multimodal items.
    Structure mirrors multi_modal_data: {"image": ["uuid1", None, "uuid3"]}.
    When a UUID is provided for an item, it is preserved in KV cache events.
    V1 uses it as the legacy hash value; V2 returns it in the optional uuid
    field while retaining the derived digest as hash. Use None for specific
    items that need content-only hashing. Items attached through
    multi_modal_embeddings take UUIDs the same way.
    """

    mm_processor_kwargs: NotRequired[Dict[str, Any]]
    """
    Optional multi-modal processor kwargs to be forwarded to the
    input processor for mm input processing. Video sampling options select
    frames of a complete clip, or at decode when the loader received them.
    They have no effect on a clip that is already sampled.
    """

    chat_template_applied: NotRequired[bool]
    """
    True when ``prompt`` is the chat template's output with one registered
    multimodal placeholder per media item already in it. Set by trtllm-serve
    and by the prompt builders in ``tensorrt_llm.inputs.utils``; input
    processors that otherwise render a raw ``prompt`` through the model's chat
    template use it verbatim when this is set.
    """


class TokensPrompt(TypedDict):
    """Schema for a tokenized prompt."""

    prompt_token_ids: List[int]
    """A list of token IDs to pass to the model."""

    multi_modal_data: NotRequired[Dict[str, Any]]
    """
    Optional multi-modal data to pass to the model,
    if the model supports it.
    """

    multi_modal_uuids: NotRequired[Dict[str, List[Any]]]
    """
    Optional user-provided UUIDs for multimodal items.
    Structure mirrors multi_modal_data: {"image": ["uuid1", None, "uuid3"]}.
    When a UUID is provided for an item, it is preserved in KV cache events.
    V1 uses it as the legacy hash value; V2 returns it in the optional uuid
    field while retaining the derived digest as hash. Use None for specific
    items that need content-only hashing. Items attached through
    multi_modal_embeddings take UUIDs the same way.
    """

    mm_processor_kwargs: NotRequired[Dict[str, Any]]
    """
    Optional multi-modal processor kwargs to be forwarded to the
    input processor for mm input processing. Video sampling options select
    frames of a complete clip, or at decode when the loader received them.
    They have no effect on a clip that is already sampled.
    """

    multi_item_part_lens: NotRequired[List[int]]
    """Metadata for multi-item scoring.

    Specifying this enables the multi-item scoring mode.
    In this mode, `prompt_token_ids` is assumed to consist of a prefix (or query) and
    multiple items (or candidates). Each part of the prompt is assumed to be followed
    by a delimiter token. The attention computation (masking and positional encodings)
    is altered such that the prefill logits correspond to those that would
    have been obtained upon running separate prefills for prefix + item1, prefix + item2,
    and so on. Currently, this feature is only supported in prefill-only execution
    via `LLM.encode`.

    The list elements should correspond, in order, to prefix length and the length of
    each following item to score (all lengths in tokens).
    See https://github.com/flashinfer-ai/flashinfer/pull/1015 for details and nomenclature.
    The length should not include the delimiter tokens.
    """

    prompt_embeds: NotRequired[torch.Tensor]
    """Precomputed ``[K, hidden_size]`` input embeddings for ``K`` prompt positions.

    Prototype: the prompt_embeds inputs may change. This is the prompt_embeds contract. Rows (float16, bfloat16 or float32)
    replace the input embedding module's output at their positions, so they must
    include any scaling that module applies. ``generate`` snapshots them at submission. It rejects
    a view larger than its backing storage, such as an ``expand`` result. The ids at those
    positions are placeholders that still feed repetition penalties and prompt
    logprobs; on the V2 KV cache manager, KV cache events report each embedding
    position as a row key rather than its id. KV blocks are reused only across
    identical ids and rows; with the V2 KV cache manager and no KV connector,
    blocks before the first row are shared with plain-token prompts. Models
    that read ids after the embedding still see the ids there (Gemma4
    per-layer embeddings use the pad id instead), so their output can depend
    on the placeholder choice.
    Requires the PyTorch backend and a model class that opts in
    (``supports_prompt_embeds``); attention data parallelism and context
    parallelism are rejected. Of the speculative decoding modes, only one-model
    MTP-Eagle takes prompt_embeds, and only when its MTP layer reads the rows
    (Qwen3-Next, Qwen3.5). It refuses them with a dynamic tree, the suffix
    automaton, relaxed acceptance or pipeline parallelism. It also refuses them
    when drafting over the target KV cache. It refuses them when the target KV
    cache manager keys blocks by rows but the draft one keys them by token ids.
    Disaggregated serving needs the V2 manager; the generation-only request
    takes the identity from the context result's ``disaggregated_params`` and
    needs no rows (any it passes must match). With ``generation_first``
    scheduling no context result exists yet, so the generation-only request
    and the context request must carry the same prompt_embeds, or neither
    carries any; the context worker fails both otherwise. Such a
    ``generation_first`` request with one-model MTP-Eagle cannot ask for
    logprobs. CSA2 remote-tail replay
    (DeepSeek-V4.1 disaggregated serving) does not take prompt_embeds.
    """

    prompt_embeds_mask: NotRequired[Union[List[bool], torch.Tensor]]
    """Length-``len(prompt_token_ids)`` bools, True where the next ``prompt_embeds``
    row replaces the token embedding; optional when there is one row per token.
    With ``multi_modal_data`` it is required and indexes ``prompt_token_ids``
    before placeholder expansion; it must not select a placeholder. Without
    ``multi_modal_data``, a request whose ids input processing changes (for
    example with ``truncate_prompt_tokens``) is refused; pass the final ids.
    """

    attention_block_prefix_len: NotRequired[int]
    """Optional prefix block length ``P`` (in tokens) for models with two-block
    bidirectional full-attention layers: tokens ``[0, P)`` attend bidirectionally
    within the prefix block and tokens ``[P, L)`` attend to ``[0, L)``.
    """


class EmbedsPrompt(TypedDict):
    """Schema for a prompt given entirely as precomputed input embeddings (prototype)."""

    prompt_embeds: torch.Tensor
    """``[L, hidden_size]``, one row per position; see ``TokensPrompt.prompt_embeds``.

    Every position schedules token id 0 as its placeholder.
    """


PromptInputs = Union[str, List[int], TextPrompt, TokensPrompt]

# Inputs ``LLM.generate`` and ``generate_async`` accept.
GenerationInputs = Union[PromptInputs, EmbedsPrompt]


@overload
def prompt_inputs(inputs: PromptInputs) -> Union[TextPrompt, TokensPrompt]:
    ...


@overload
def prompt_inputs(
        inputs: GenerationInputs
) -> Union[TextPrompt, TokensPrompt, EmbedsPrompt]:
    ...


def prompt_inputs(
        inputs: GenerationInputs
) -> Union[TextPrompt, TokensPrompt, EmbedsPrompt]:
    if isinstance(inputs, str):
        prompt_inputs = TextPrompt(prompt=inputs)
    elif isinstance(inputs, list):
        assert len(inputs) == 0 or isinstance(inputs[0], int)
        prompt_inputs = TokensPrompt(prompt_token_ids=inputs)
    elif isinstance(inputs, dict):
        assert inputs.get("prompt") is not None \
            or inputs.get("prompt_token_ids") is not None \
            or inputs.get("prompt_embeds") is not None
        return inputs
    else:
        raise TypeError(
            f"Invalid type of inputs for llm.generate: {type(inputs)}")

    return prompt_inputs
