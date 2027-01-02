# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Chat request -> prompt: the single preparation pipeline.

Every caller that turns a chat request into a prompt goes through here: the chat
route, the KV-aware router, ``count_tokens``, the resource governor, Responses,
the multimodal encoder route and the standalone renderer. The pipeline is:

1. :func:`prepare_chat_request`: model-extension preprocessing and tool dicts;
2. template rendering with the server template, processor and extension rules;
3. the forced named-tool prefix, when the caller supplies one;
4. optional tokenization: the tokenizer-native renderer's own ids when they are the
   prompt, otherwise the engine's own text tokenizer.

:func:`render_conversation` is steps 2-4 for a caller that already parsed the
conversation (the chat route overlaps media loading with rendering).
:func:`render_chat` runs the whole pipeline for a caller that has only a request.

Control-token spellings in the messages, tools or documents are encoded as text
(see :mod:`.control_tokens`). Such a prompt comes back as token ids, with no
``text``, also from a caller that did not ask for tokenization. A forced
named-tool prefix is still encoded as usual, so on such a prompt a forced
function name that spells a control token, which the prefix would repeat, is
refused.
"""

from __future__ import annotations

import asyncio
import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Dict, List, Optional, Tuple

import numpy as np
from pydantic import ValidationError

from tensorrt_llm.inputs.tokenization import tokenize_prompt
from tensorrt_llm.inputs.utils import (
    _has_python_chat_template,
    apply_chat_template,
    async_apply_chat_template,
    gather_or_cancel,
    rendered_hf_chat_template_source,
    renders_from_loaded_media,
    uses_tokenizer_native_renderer,
)
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve.chat_utils import (
    close_media_loads,
    conversation_media,
    parse_chat_messages_coroutines,
)
from tensorrt_llm.serve.prompt_embeds import has_prompt_embeds_parts
from tensorrt_llm.serve.serving_extensions import ServingExtension
from tensorrt_llm.tokenizer import TransformersTokenizer

from .control_tokens import ControlTokens, control_tokens, encode_as_text
from .prompt_types import (
    HarmonyConversionError,
    RenderedPrompt,
    UnrenderableMessagesError,
    UnsupportedRenderError,
)
from .resources import RenderResources

if TYPE_CHECKING:
    from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest


@dataclass
class PreparedChat:
    """A chat request after extension preprocessing, ready to render."""

    request: Any
    tool_dicts: Optional[List[Dict[str, Any]]]


def prepare_chat_request(request: "ChatCompletionRequest", res: RenderResources) -> PreparedChat:
    """Run the model extension's preprocessing and dump the request's tools.

    Mutates ``request`` in place (the extension derives chat-template kwargs from
    request-level fields), exactly as the chat route always has.
    """
    # Deferred: openai_protocol pulls in the whole request-model stack.
    from tensorrt_llm.serve.openai_protocol import ensure_request_chat_template_allowed

    ensure_request_chat_template_allowed(request, res.allow_request_chat_template)
    extension = res.extension
    extension.apply_chat_extensions_with_resources(request, res)
    if request.tool_choice == "required" and extension.required_tool_choice_mode() is None:
        # Schema-accepting "required" everywhere but enforcing it only for models
        # whose extension allows it would silently degrade to "auto" elsewhere;
        # reject loudly for models that cannot honor it (a 400 on the routes).
        raise UnsupportedRenderError("tool_choice='required' is not supported for this model.")
    tool_dicts = (
        None
        if request.tools is None
        else [extension.serialize_tool(tool) for tool in request.tools]
    )
    return PreparedChat(request=request, tool_dicts=tool_dicts)


def _template_kwargs(
    res: RenderResources,
    *,
    conversation: Any,
    mm_placeholder_counts: Any,
    add_generation_prompt: bool,
    tools: Optional[List[Dict[str, Any]]],
    documents: Any,
    chat_template: Optional[str],
    chat_template_kwargs: Optional[Dict[str, Any]],
    injected_chat_template_kwargs: Any,
    enable_tokenize: bool,
    mm_data: Optional[Dict[str, Any]] = None,
    allow_i32_array: bool = False,
) -> Dict[str, Any]:
    kwargs = dict(
        model_type=res.model_type or "",
        tokenizer=res.tokenizer,
        processor=res.processor,
        conversation=conversation,
        add_generation_prompt=add_generation_prompt,
        mm_placeholder_counts=mm_placeholder_counts,
        tools=tools,
        documents=documents,
        chat_template=chat_template or res.default_chat_template,
        chat_template_kwargs=chat_template_kwargs or {},
        injected_chat_template_kwargs=injected_chat_template_kwargs,
        enable_tokenize=enable_tokenize,
    )
    if mm_data is not None:
        kwargs["mm_data"] = mm_data
    if allow_i32_array:
        kwargs["allow_i32_array"] = True
    return kwargs


def _prompt_is_native_ids(
    res: RenderResources,
    *,
    chat_template: Optional[str],
    forced_prefix: Optional[str],
    add_special_tokens: bool,
    truncate_prompt_tokens: Optional[int],
) -> bool:
    """Whether the prompt is the tokenizer-native renderer's own token ids.

    Such a renderer (see ``uses_tokenizer_native_renderer``) tokenizes segment by segment: its
    structural markers become control tokens and message content stays ordinary text, so a
    control-token string inside user or tool text stays text. Encoding its rendered string
    instead turns that string into a control token, or into an id past the vocabulary. Its ids
    are the prompt only when nothing is appended to them, added around them or cut from them.
    """
    return (
        forced_prefix is None
        and not add_special_tokens
        and truncate_prompt_tokens is None
        and uses_tokenizer_native_renderer(
            res.tokenizer, res.processor, chat_template or res.default_chat_template
        )
    )


def tokenize_rendered(
    res: RenderResources,
    text: str,
    *,
    add_special_tokens: bool = False,
    truncate_prompt_tokens: Optional[int] = None,
    encode_rendered: Optional[Callable[[str, Any], List[int]]] = None,
) -> List[int]:
    """Tokenize rendered prompt text the way the engine does.

    ``encode_rendered`` lets a caller with its own cache (the router) replace the
    plain ``encode`` call; it is used only for the plain no-special-token,
    no-truncation call it was written for.
    """
    plain_call = not add_special_tokens and truncate_prompt_tokens is None
    if encode_rendered is not None and plain_call:
        return encode_rendered(text, res.tokenizer)
    input_processor = res.input_processor
    if input_processor is None:
        return tokenize_prompt(
            res.tokenizer,
            text,
            add_special_tokens=add_special_tokens,
            truncate_prompt_tokens=truncate_prompt_tokens,
        )
    # Deferred: the registry module is heavy and only needed to check the kind.
    from tensorrt_llm.inputs.registry import DefaultInputProcessor

    if not isinstance(input_processor, DefaultInputProcessor):
        raise UnsupportedRenderError(
            f"This model tokenizes through {type(input_processor).__name__}, not the default "
            "text tokenizer; rendering its prompts is not supported."
        )
    params = SamplingParams(
        add_special_tokens=add_special_tokens, truncate_prompt_tokens=truncate_prompt_tokens
    )
    ids, _ = input_processor({"prompt": text}, params)
    return ids


_NATIVE_THINKING_TAIL_TOKENS = 16


def prefer_native_ids_for_chat(
    conversation: Any,
    input_processor: Any,
    *,
    disaggregated_params: Any = None,
) -> bool:
    """Whether chat, Responses, or mm_encoder routes can request native tokenizer IDs."""
    if (
        disaggregated_params is not None
        and getattr(disaggregated_params, "multimodal_embedding_handles", None) is not None
        and getattr(disaggregated_params, "multimodal_input_layout", None) is None
    ):
        return False
    if not any(message.get("media") for message in conversation):
        return True
    if not getattr(input_processor, "prefers_native_mm_token_ids", False):
        return False
    if any(
        isinstance(item, dict) and item.get("is_embedding")
        for message in conversation
        for item in (message.get("media") or ())
    ):
        return False
    return True


def _decode_prompt_tail(tokenizer: Any, token_ids: List[int]) -> Optional[str]:
    """Decode a small suffix of native token IDs for prefilled-thinking resolution."""
    if not token_ids or tokenizer is None:
        return None
    decode = getattr(tokenizer, "decode", None)
    if not callable(decode):
        return None
    try:
        tail = decode(token_ids[-_NATIVE_THINKING_TAIL_TOKENS:], skip_special_tokens=False)
    except Exception:
        return None
    return tail if isinstance(tail, str) else None


def _finish(
    res: RenderResources,
    rendered: Any,
    *,
    forced_prefix: Optional[str],
    tokenize: bool,
    add_special_tokens: bool,
    truncate_prompt_tokens: Optional[int],
    encode_rendered: Optional[Callable[[str, Any], List[int]]],
    allow_i32_array: bool = False,
) -> RenderedPrompt:
    if not isinstance(rendered, str):
        if (
            allow_i32_array
            and isinstance(rendered, np.ndarray)
            and rendered.ndim == 1
            and np.issubdtype(rendered.dtype, np.integer)
        ):
            arr = np.ascontiguousarray(rendered, dtype=np.int32)
            if truncate_prompt_tokens is not None:
                arr = arr[-truncate_prompt_tokens:]
            return RenderedPrompt(token_ids_i32=arr)
        # A native renderer that tokenizes for itself returns ids; truncation keeps their
        # last ``truncate_prompt_tokens``, as it does a text prompt's.
        if hasattr(rendered, "tolist"):
            token_ids = rendered.tolist()
        elif isinstance(rendered, list):
            token_ids = rendered
        else:
            token_ids = list(rendered)
        if truncate_prompt_tokens is not None:
            token_ids = token_ids[-truncate_prompt_tokens:]
        return RenderedPrompt(
            token_ids=token_ids,
            template_text=_decode_prompt_tail(res.tokenizer, token_ids),
        )
    template_text = rendered
    prefix_applied = False
    if forced_prefix is not None:
        # Force the model to start generation inside the tool call.
        rendered = rendered + forced_prefix
        prefix_applied = True
    token_ids = None
    if tokenize:
        token_ids = tokenize_rendered(
            res,
            rendered,
            add_special_tokens=add_special_tokens,
            truncate_prompt_tokens=truncate_prompt_tokens,
            encode_rendered=encode_rendered,
        )
    return RenderedPrompt(
        text=rendered,
        template_text=template_text,
        token_ids=token_ids,
        prefix_applied=prefix_applied,
    )


def _control_tokens(res: RenderResources, kwargs: Dict[str, Any]) -> Optional[ControlTokens]:
    """The control tokens the inputs of this render spell, or None if they spell none.

    Only for prompts whose ids can replace the text: text-only, rendered by a Jinja template,
    and tokenized by the default text tokenizer of a Hugging Face fast tokenizer.
    """
    if not res.control_tokens_as_text or res.use_harmony:
        return None
    conversation = kwargs["conversation"]
    if any(message.get("media") for message in conversation) or any(
        kwargs["mm_placeholder_counts"] or ()
    ):
        return None
    if res.input_processor is not None:
        # Deferred: the registry module is heavy and only needed to check the kind.
        from tensorrt_llm.inputs.registry import DefaultInputProcessor

        if not isinstance(res.input_processor, DefaultInputProcessor):
            return None
    tokenizer = getattr(res.tokenizer, "tokenizer", res.tokenizer)
    # The engine encodes with ``res.tokenizer``: a custom wrapper may encode differently.
    if res.tokenizer is not tokenizer and type(res.tokenizer) is not TransformersTokenizer:
        return None
    if _has_python_chat_template(tokenizer):
        return None
    # None for a renderer without a Jinja template (passthrough models, the DeepSeek tokenizers).
    template = rendered_hf_chat_template_source(
        tokenizer=res.tokenizer,
        processor=res.processor,
        chat_template=kwargs["chat_template"],
        tools=kwargs["tools"],
        model_type=kwargs["model_type"],
    )
    if template is None:
        return None
    tokens = control_tokens(tokenizer, template)
    if tokens is None or not tokens.found_in(*_inputs_to_mark(kwargs)):
        return None
    return tokens


def _inputs_to_mark(kwargs: Dict[str, Any]) -> Tuple[Any, Any, Any, Any]:
    """The request's inputs to the template, which may spell control tokens.

    The template kwargs are among them, as in transformers' ``sanitize_control_tokens``: a
    template can print one (Llama 3.1's ``date_string``).
    """
    return (
        kwargs["conversation"],
        kwargs["tools"],
        kwargs["documents"],
        kwargs["chat_template_kwargs"],
    )


def _encode_control_tokens_as_text(
    res: RenderResources,
    kwargs: Dict[str, Any],
    rendered: str,
    tokens: ControlTokens,
    *,
    forced_prefix: Optional[str],
    add_special_tokens: bool,
    truncate_prompt_tokens: Optional[int],
) -> Optional[RenderedPrompt]:
    """The prompt with the inputs' control-token spellings encoded as text, as token ids.

    None when nothing is left to mark (see :func:`.control_tokens.encode_as_text`); the
    plain ``rendered`` then stands.
    """

    def render(conversation: Any, tools: Any, documents: Any, chat_template_kwargs: Any) -> str:
        return apply_chat_template(
            **{
                **kwargs,
                "conversation": conversation,
                "tools": tools,
                "documents": documents,
                "chat_template_kwargs": chat_template_kwargs,
            }
        )

    encoded = encode_as_text(
        tokens,
        getattr(res.tokenizer, "tokenizer", res.tokenizer),
        render,
        rendered,
        _inputs_to_mark(kwargs),
        # Encoded as usual: the server writes the forced prefix, and render_conversation refuses
        # a ``forced_tool_name`` that spells a control token.
        suffix=forced_prefix or "",
        add_special_tokens=add_special_tokens,
        truncate_prompt_tokens=truncate_prompt_tokens,
    )
    if encoded is None:
        return None
    template_text, token_ids = encoded
    return RenderedPrompt(
        template_text=template_text,
        token_ids=token_ids,
        prefix_applied=forced_prefix is not None,
    )


async def render_conversation(
    res: RenderResources,
    *,
    conversation: Any,
    mm_placeholder_counts: Any,
    add_generation_prompt: bool,
    tools: Optional[List[Dict[str, Any]]] = None,
    documents: Any = None,
    chat_template: Optional[str] = None,
    chat_template_kwargs: Optional[Dict[str, Any]] = None,
    injected_chat_template_kwargs: Any = None,
    forced_prefix: Optional[str] = None,
    forced_tool_name: Optional[str] = None,
    tokenize: bool = False,
    prefer_native_ids: bool = False,
    add_special_tokens: bool = False,
    truncate_prompt_tokens: Optional[int] = None,
    encode_rendered: Optional[Callable[[str, Any], List[int]]] = None,
    mm_data: Optional[Dict[str, Any]] = None,
    allow_i32_array: bool = False,
    control_tokens_as_text: bool = True,
) -> RenderedPrompt:
    """Render an already-parsed conversation without blocking the event loop.

    ``tokenize`` returns token ids. ``prefer_native_ids`` is for a caller whose engine tokenizes
    the text itself (with ``add_special_tokens`` and ``truncate_prompt_tokens``): it returns the
    tokenizer-native renderer's own ids when they are the prompt (see
    :func:`_prompt_is_native_ids`), and the text otherwise. ``add_special_tokens`` and
    ``truncate_prompt_tokens`` also apply to a prompt that comes back as ids because
    control-token text was encoded as text.

    ``mm_data`` is the loaded media, for a renderer that needs it (see
    ``renders_from_loaded_media``); others render without it. Such a renderer returns
    token ids, which ``truncate_prompt_tokens`` truncates even when ``tokenize`` is off; a
    truncation that would cut the media's tokens raises ``ValueError``.

    ``forced_tool_name`` is the function that ``forced_prefix`` calls; a caller that builds the
    prefix from a request's function name passes it. The prefix is encoded as usual, so when
    control-token text is encoded as text, a name that spells a control token raises
    ``ValueError``: the prefix would make it the token, while its copy in ``tools`` stays text.

    ``control_tokens_as_text=False`` renders without encoding control-token text as text, for a
    caller that needs the prompt as text and escapes its inputs itself (the Decisions routes).
    """
    native_ids = (tokenize or prefer_native_ids) and _prompt_is_native_ids(
        res,
        chat_template=chat_template,
        forced_prefix=forced_prefix,
        add_special_tokens=add_special_tokens,
        truncate_prompt_tokens=truncate_prompt_tokens,
    )
    kwargs = _template_kwargs(
        res,
        conversation=conversation,
        mm_placeholder_counts=mm_placeholder_counts,
        add_generation_prompt=add_generation_prompt,
        tools=tools,
        documents=documents,
        chat_template=chat_template,
        chat_template_kwargs=chat_template_kwargs,
        injected_chat_template_kwargs=injected_chat_template_kwargs,
        enable_tokenize=native_ids,
        mm_data=mm_data,
        allow_i32_array=allow_i32_array,
    )
    rendered = await async_apply_chat_template(**kwargs)
    if (
        truncate_prompt_tokens is not None
        and not isinstance(rendered, str)
        and len(rendered) > truncate_prompt_tokens
        and any(mm_data.values() if mm_data else ())
    ):
        raise ValueError(
            f"truncate_prompt_tokens={truncate_prompt_tokens} would cut a prompt of "
            f"{len(rendered)} tokens that carries media; its media tokens cannot be truncated."
        )
    tokens = (
        _control_tokens(res, kwargs)
        if control_tokens_as_text and isinstance(rendered, str)
        else None
    )
    if tokens is not None:
        spelled = (
            tokens.pattern.search(forced_tool_name)
            if forced_prefix is not None and forced_tool_name is not None
            else None
        )
        if spelled is not None:
            raise ValueError(
                f"tool_choice cannot force the function {forced_tool_name!r}: its name spells "
                f"the control token {spelled.group(0)!r}."
            )
        # Renders again and tokenizes: CPU work that scales with the prompt.
        as_text = await asyncio.to_thread(
            _encode_control_tokens_as_text,
            res,
            kwargs,
            rendered,
            tokens,
            forced_prefix=forced_prefix,
            add_special_tokens=add_special_tokens,
            truncate_prompt_tokens=truncate_prompt_tokens,
        )
        if as_text is not None:
            return as_text
    if tokenize:
        # Tokenization is CPU work that scales with the prompt; keep it off the loop.
        return await asyncio.to_thread(
            _finish,
            res,
            rendered,
            forced_prefix=forced_prefix,
            tokenize=True,
            add_special_tokens=add_special_tokens,
            truncate_prompt_tokens=truncate_prompt_tokens,
            encode_rendered=encode_rendered,
            allow_i32_array=allow_i32_array,
        )
    return _finish(
        res,
        rendered,
        forced_prefix=forced_prefix,
        tokenize=False,
        add_special_tokens=add_special_tokens,
        truncate_prompt_tokens=truncate_prompt_tokens,
        encode_rendered=encode_rendered,
        allow_i32_array=allow_i32_array,
    )


async def render_conversation_with_media(
    res: RenderResources, mm_coroutines: Awaitable[Tuple[Any, Any]], **render_kwargs: Any
) -> Tuple[RenderedPrompt, Tuple[Any, Any]]:
    """Render a parsed conversation and load its media.

    Returns ``(rendered, (mm_data, mm_embeddings))``. Rendering overlaps the media
    loading, unless the model's renderer needs the loaded media (see
    ``renders_from_loaded_media``); it then renders afterwards, from the
    loaded media, which rules out precomputed embeddings: a conversation with
    embedding parts is rejected before any media is loaded. ``render_kwargs``
    are those of :func:`render_conversation`.
    """
    if not renders_from_loaded_media(res.model_type):
        # A render failure cancels the media loads still running.
        rendered, media = await gather_or_cancel(
            render_conversation(res, **render_kwargs), mm_coroutines
        )
        return rendered, media
    conversation = render_kwargs["conversation"]
    if any(item["is_embedding"] for item in conversation_media(conversation)):
        close_media_loads(conversation, mm_coroutines)
        raise ValueError(
            "This model renders its prompt from the loaded media, so it cannot take "
            "multimodal embeddings."
        )
    mm_data, mm_embeddings = await mm_coroutines
    rendered = await render_conversation(res, mm_data=mm_data, **render_kwargs)
    return rendered, (mm_data, mm_embeddings)


_MEDIA_PART_MARKERS = ("image", "video", "audio")


def _is_passthrough_model(res: RenderResources) -> bool:
    """Whether the model registered the skip-the-chat-template content format."""
    if res.model_type is None:
        return False
    # Deferred: the registry module is heavy.
    from tensorrt_llm.inputs.content_format import ContentFormat
    from tensorrt_llm.inputs.registry import MULTIMODAL_PLACEHOLDER_REGISTRY

    return (
        MULTIMODAL_PLACEHOLDER_REGISTRY.get_content_format(res.model_type)
        == ContentFormat.PASSTHROUGH
    )


def _has_media(messages: Any) -> bool:
    """Whether any message carries a media content part."""
    for message in messages or []:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            part_type = part.get("type", "") if isinstance(part, dict) else ""
            if any(marker in part_type for marker in _MEDIA_PART_MARKERS):
                return True
    return False


def _parse_text_conversation(
    request: "ChatCompletionRequest",
    res: RenderResources,
    raw_messages: Optional[List[Any]] = None,
):
    """Parse ``request.messages``; media is detected, never loaded.

    ``request.messages`` is a single-pass validating iterator that rejects extra
    fields (object-valued tool-call arguments, for one). The chat route then falls
    back to the raw JSON body's messages, and so does this: a caller that has the
    body passes ``raw_messages``. Without them the messages cannot be recovered, and
    guessing would silently drop content, so the request is reported as unsupported.
    """
    try:
        return parse_chat_messages_coroutines(
            request.messages,
            res.hf_config,
            res.multimodal_server_config,
            request_media_io_kwargs=getattr(request, "media_io_kwargs", None),
            model_type_override=res.model_type,
            resolve_media=False,
        )
    except ValidationError as error:
        if raw_messages is None:
            raise UnrenderableMessagesError(
                "The messages carry fields the request model rejects; they can only be "
                "rendered from the raw request body."
            ) from error
        return parse_chat_messages_coroutines(
            raw_messages,
            res.hf_config,
            res.multimodal_server_config,
            request_media_io_kwargs=getattr(request, "media_io_kwargs", None),
            model_type_override=res.model_type,
            resolve_media=False,
        )


def _without_media(messages: Any) -> List[Any]:
    """The messages with every non-text content part left out."""
    result = []
    for original in messages:
        message = dict(original)
        tool_calls = message.get("tool_calls")
        if tool_calls is not None and not isinstance(tool_calls, list):
            # Written back too: the router forwards this request, and the drained iterator
            # would leave it without its tool calls.
            message["tool_calls"] = list(tool_calls)
            if isinstance(original, dict):
                original["tool_calls"] = message["tool_calls"]
        content = message.get("content")
        if isinstance(content, list):
            message["content"] = [
                part for part in content if isinstance(part, dict) and part.get("type") == "text"
            ]
        result.append(message)
    return result


def render_chat(
    request: "ChatCompletionRequest",
    res: RenderResources,
    *,
    tokenize: bool = True,
    encode_rendered: Optional[Callable[[str, Any], List[int]]] = None,
    raw_messages: Optional[List[Any]] = None,
) -> RenderedPrompt:
    """Render a text-only chat request into a prompt, synchronously.

    The whole pipeline for a caller that has only a request. ``prompt_embeds``
    parts raise :class:`UnsupportedRenderError`; otherwise a request that
    already carries ``prompt_token_ids`` renders to exactly those. Multimodal
    input raises :class:`UnsupportedRenderError` rather than returning ids that
    ignore the media, and so do messages the request model rejects unless the
    caller passes the raw body's ``raw_messages`` (see :func:`_parse_text_conversation`).
    """
    if has_prompt_embeds_parts(request.messages) or has_prompt_embeds_parts(raw_messages):
        # The parts' rows replace their marker text only on the chat route.
        raise UnsupportedRenderError("prompt_embeds parts are not supported by prompt rendering.")
    if request.prompt_token_ids is not None:
        return RenderedPrompt(token_ids=list(request.prompt_token_ids))
    prepared = prepare_chat_request(request, res)

    if res.use_harmony:
        if getattr(request.tool_choice, "function", None) is not None:
            # The Harmony chat route refuses a named tool_choice rather than degrade it to
            # "auto"; ids rendered for it would not be an executable prompt.
            raise UnsupportedRenderError(
                "tool_choice with a named function is not yet supported for harmony / "
                "GPT-OSS models."
            )
        token_ids = res.extension.render_prompt(request, res)
        if token_ids is not None:
            return RenderedPrompt(token_ids=list(token_ids))

    if _has_media(request.messages):
        raise UnsupportedRenderError("Multimodal input is not supported by prompt rendering.")
    if _is_passthrough_model(res):
        # The model's own processor builds the prompt; the text the chat route
        # derives here is only its input, not the executed prompt.
        raise UnsupportedRenderError(
            f"Model type {res.model_type!r} builds its prompt in its own input processor; "
            "rendering its prompts is not supported."
        )
    conversation, mm_coroutine, mm_placeholder_counts, _mm_item_order = _parse_text_conversation(
        request, res, raw_messages
    )
    # Nothing here loads media; close the coroutine instead of leaving it to be reported
    # as never awaited.
    mm_coroutine.close()
    # The chat route executes the tokenizer-native renderer's own ids when they are the prompt
    # (see ``render_conversation``), so these are the ids to count and route on as well.
    native_ids = tokenize and _prompt_is_native_ids(
        res,
        chat_template=request.chat_template,
        forced_prefix=None,
        add_special_tokens=request.add_special_tokens,
        truncate_prompt_tokens=request.truncate_prompt_tokens,
    )
    kwargs = _template_kwargs(
        res,
        conversation=conversation,
        mm_placeholder_counts=mm_placeholder_counts,
        add_generation_prompt=request.add_generation_prompt,
        tools=prepared.tool_dicts,
        documents=request.documents,
        chat_template=request.chat_template,
        chat_template_kwargs=request.chat_template_kwargs,
        injected_chat_template_kwargs=request.injected_chat_template_kwargs,
        enable_tokenize=native_ids,
    )
    rendered = apply_chat_template(**kwargs)
    tokens = _control_tokens(res, kwargs) if isinstance(rendered, str) else None
    result = None
    if tokens is not None:
        result = _encode_control_tokens_as_text(
            res,
            kwargs,
            rendered,
            tokens,
            forced_prefix=None,
            add_special_tokens=request.add_special_tokens,
            truncate_prompt_tokens=request.truncate_prompt_tokens,
        )
    if result is None:
        result = _finish(
            res,
            rendered,
            forced_prefix=None,
            tokenize=tokenize,
            add_special_tokens=request.add_special_tokens,
            truncate_prompt_tokens=request.truncate_prompt_tokens,
            encode_rendered=encode_rendered,
        )
    result.context = preparation_context(request, res, result)
    return result


class _LengthExtension(ServingExtension):
    """No extension hooks, but the model's tool serialization (kimi_k3 drops null defaults)."""

    def __init__(self, model_extension: ServingExtension):
        self._model_extension = model_extension

    def serialize_tool(self, tool: Any) -> Dict[str, Any]:
        return self._model_extension.serialize_tool(tool)


def render_chat_for_length(
    request: "ChatCompletionRequest",
    res: RenderResources,
    *,
    encode_rendered: Optional[Callable[[str, Any], List[int]]] = None,
) -> RenderedPrompt:
    """Render a request ``render_chat`` refuses, for a caller that only needs its length.

    Renders a copy that ``render_chat`` accepts: media left out, a forcing ``tool_choice``
    (``required`` or a named function) cleared, and the model treated as a plain text model
    (no extension hooks, no own input processor). System blocks, tools and the chat template
    stay in the length; the media's own tokens do not. Harmony falls back to the tokenizer's
    template for messages it cannot convert.

    The result is not an executable prompt and must never be forwarded to a worker. Messages
    the request model rejects raise :class:`UnrenderableMessagesError`.
    """
    try:
        messages = _without_media(request.messages)
    except ValidationError as error:
        raise UnrenderableMessagesError(
            "The messages carry fields the request model rejects; they can only be "
            "rendered from the raw request body."
        ) from error
    update: Dict[str, Any] = {"messages": messages}
    if request.tool_choice == "required" or getattr(request.tool_choice, "function", None):
        # "none" and "auto" change which tools are rendered; keep them.
        update["tool_choice"] = None
    text_only = request.model_copy(update=update)
    if res.use_harmony:
        try:
            token_ids = res.extension.render_prompt(text_only, res)
        except HarmonyConversionError:
            if res.tokenizer is None:
                raise
        else:
            if token_ids is not None:
                return RenderedPrompt(token_ids=list(token_ids))
    plain = dataclasses.replace(
        res,
        model_type="" if _is_passthrough_model(res) else res.model_type,
        hf_config=None,
        input_processor=None,
        extension=_LengthExtension(res.extension),
        use_harmony=False,
    )
    return render_chat(text_only, plain, encode_rendered=encode_rendered)


def prompt_tokens_excluded_from_usage(
    request: "ChatCompletionRequest", res: RenderResources
) -> int:
    """Rendered prompt tokens the chat route leaves out of the reported prompt usage.

    ``RenderResources.prompt_tokens_excluded_from_usage`` asked with how ``request`` is
    rendered (kimi_k3: the trailing generation channel opener); the model still sees those
    tokens. The chat route, its preparation context and count_tokens all ask here, so they
    leave out the same tokens.
    """
    return res.prompt_tokens_excluded_from_usage(
        add_generation_prompt=request.add_generation_prompt,
        pre_tokenized=request.prompt_token_ids is not None
        or request.prompt_token_ids_b64 is not None,
        request_chat_template=request.chat_template,
    )


def preparation_context(
    request: "ChatCompletionRequest", res: RenderResources, rendered: RenderedPrompt
) -> Dict[str, Any]:
    """Decisions the chat route derives from the rendered prompt.

    A worker given token ids never sees the rendered text, so it cannot make these
    decisions itself; they are computed here, where the prompt is rendered, and carried
    with the ids (see ``PreparedContext``). ``request`` is the request as rendered, so it
    does not yet carry ``prompt_token_ids``.
    """
    excluded = prompt_tokens_excluded_from_usage(request, res)
    thinking: Dict[str, bool] = {}
    if rendered.template_text and request.add_generation_prompt:
        # Deferred: the reasoning parsers module is only needed here.
        from tensorrt_llm.llmapi.reasoning import ReasoningParserFactory

        # For every parser that reads its mode off the prompt, not only the one this
        # renderer was configured with: that setting is not part of the compatibility
        # check, so the executing worker picks the entry for its own parser.
        for parser in ReasoningParserFactory.keys():
            if not ReasoningParserFactory.resolves_thinking_from_prompt(parser):
                continue
            mode = ReasoningParserFactory.resolve_prefilled_thinking(parser, rendered.template_text)
            if mode is not None:
                thinking[parser] = mode
    return {"prompt_tokens_excluded_from_usage": excluded, "resolved_thinking": thinking}


async def arender_chat(
    request: "ChatCompletionRequest",
    res: RenderResources,
    *,
    tokenize: bool = True,
    encode_rendered: Optional[Callable[[str, Any], List[int]]] = None,
    raw_messages: Optional[List[Any]] = None,
) -> RenderedPrompt:
    """:func:`render_chat` off the event loop."""
    return await asyncio.to_thread(
        render_chat,
        request,
        res,
        tokenize=tokenize,
        encode_rendered=encode_rendered,
        raw_messages=raw_messages,
    )
