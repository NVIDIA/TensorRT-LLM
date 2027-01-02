# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import secrets
import string
import uuid
from functools import lru_cache
from pathlib import Path
from typing import (Any, Awaitable, Callable, Coroutine, Dict, Iterable, List,
                    Literal, Optional, Tuple, TypeAlias, TypedDict, Union, cast)

from openai.types.chat import ChatCompletionContentPartImageParam
from openai.types.chat import \
    ChatCompletionContentPartParam as OpenAIChatCompletionContentPartParam
from openai.types.chat import (ChatCompletionContentPartTextParam,
                               ChatCompletionMessageParam)
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from transformers import AutoConfig
from typing_extensions import Required

from tensorrt_llm.inputs import (ContentFormat, ConversationMessage,
                                 MultimodalData, MultimodalDataTracker)
from tensorrt_llm.inputs.media_io import (MEDIA_IO_REGISTRY, BaseMediaIO,
                                          is_local_media_url)
from tensorrt_llm.inputs.model_config import resolve_top_level_model_type
from tensorrt_llm.inputs.multimodal import MultimodalServerConfig
from tensorrt_llm.inputs.registry import (MULTIMODAL_PLACEHOLDER_REGISTRY,
                                          _identifies_media_items)
from tensorrt_llm.inputs.tensor_payload import async_load_base64_tensor_sized
from tensorrt_llm.inputs.utils import (NATIVE_MISTRAL_MODEL_TYPES,
                                       apply_mm_placeholders,
                                       close_pending_loads)
from tensorrt_llm.logger import logger
from tensorrt_llm.serve.prompt_embeds import (PROMPT_EMBEDS_PART_TYPE,
                                              ChatPromptEmbedsPart,
                                              new_chat_part)
from tensorrt_llm.serve.serving_extensions import get_serving_extension


class VideoURL(TypedDict):
    """Type definition for video URL structure."""
    url: Required[str]


class ChatCompletionContentPartVideoParam(TypedDict, total=False):
    """Type definition for video content part parameters."""
    video_url: Required[VideoURL]
    type: Required[Literal["video_url"]]


class _AudioURL(TypedDict):
    url: str


class _AudioURLPart(TypedDict):
    type: Literal["audio_url"]
    audio_url: _AudioURL


class ImageEmbedsData(TypedDict, total=False):
    """Type definition for serialized image embeddings structure."""
    data: Required[str]
    # Image grid (t, h, w) from the image processor. mRoPE models need it.
    image_grid_thw: List[int]


class VideoEmbedsData(TypedDict, total=False):
    """Serialized video embeddings with the grid and timing they were encoded with."""
    data: Required[str]
    # Required by the model, which rejects a video item without it.
    video_grid_thw: List[int]
    video_timestamps: List[float]
    fps: float
    frames_indices: List[int]
    second_per_grid_ts: float


class ChatCompletionContentPartImageEmbedsParam(TypedDict, total=False):
    """Type definition for image embeddings passed in base64-encoded PyTorch tensor format."""
    image_embeds: Required[
        # TODO: Besides "data", could support "url" and "ipc_handle" in the future.
        ImageEmbedsData]
    type: Required[Literal["image_embeds"]]


class ChatCompletionContentPartVideoEmbedsParam(TypedDict, total=False):
    """Video embeddings passed as a base64-encoded PyTorch tensor plus metadata."""
    video_embeds: Required[VideoEmbedsData]
    type: Required[Literal["video_embeds"]]


# Type Aliases and Constants
ChatCompletionContentPartParam: TypeAlias = Union[
    OpenAIChatCompletionContentPartParam,
    ChatCompletionContentPartVideoParam,
    _AudioURLPart,
    ChatCompletionContentPartImageEmbedsParam,
    ChatCompletionContentPartVideoEmbedsParam,
    str,
]

VALID_MESSAGE_CONTENT_MM_PART_TYPES = frozenset([
    "text",
    "image_url",
    "video_url",
    "audio_url",
    "input_audio",
    "image_embeds",
    "video_embeds",
])

MM_EMBEDS_MAX_BYTES_ENV = "TRTLLM_MM_EMBEDS_MAX_BYTES"
# Rejects malformed tensors while leaving room for real projector outputs,
# deepstack levels included, and keeps their sums far inside float16's range.
# It does not make untrusted embeddings safe: rows crafted within it can still
# overflow a model served in float16.
_MM_EMBEDS_MAX_ABS = 1024.0
# A part costs a decode job and its bookkeeping whatever its size, so it is
# charged as at least 64 KiB: the default limit then admits 4,096 parts.
_MM_EMBEDS_MIN_PART_BYTES = 64 * 1024

# Metadata a client may send next to "data", per embeddings part type.
_EMBEDS_METADATA_KEYS = {
    "image_embeds":
    frozenset({"image_grid_thw"}),
    "video_embeds":
    frozenset({
        "video_grid_thw", "video_timestamps", "fps", "frames_indices",
        "second_per_grid_ts"
    }),
}

MM_PARSER_MAP: dict[str, Callable[[ChatCompletionContentPartParam], Union[
    str, dict[str, str], None]]] = {
        "text":
        lambda part: cast(ChatCompletionContentPartTextParam, part).get("text"),
        "image_url":
        lambda part: cast(ChatCompletionContentPartImageParam, part).get(
            "image_url", {}).get("url"),
        "video_url":
        lambda part: cast(ChatCompletionContentPartVideoParam, part).get(
            "video_url", {}).get("url"),
        "audio_url":
        lambda part: cast(_AudioURLPart, part).get("audio_url", {}).get("url"),
        "input_audio":
        lambda part: cast(dict, part).get("input_audio", None),
        "image_embeds":
        lambda part: cast(dict, part).get("image_embeds", None),
        "video_embeds":
        lambda part: cast(dict, part).get("video_embeds", None),
    }


def _parse_embeds_part(
        part_type: str, content: Any,
        mm_data_tracker: MultimodalDataTracker) -> Coroutine[Any, Any, Any]:
    """Validate an embeddings part and return the coroutine that decodes it.

    Every embeddings part in the request is charged against the server's
    `embeds_max_bytes`, at least 64 KiB a part. Its base64 length, less line
    breaks, is an estimate checked before decoding. Its decoded archive is
    then charged. Decoding runs off the event loop, at most 8 parts
    of a request at once. A part with metadata
    yields the `{"mm_embeddings": tensor, **metadata}` item the LLM API takes
    in `multi_modal_embeddings`; a part without metadata yields the tensor.
    """
    if not isinstance(content, dict):
        raise ValueError(
            f"'{part_type}' must be an object with a 'data' field.")
    data = content.get("data")
    if not isinstance(data, str) or not data:
        raise ValueError(
            f"'{part_type}' requires a non-empty base64 'data' string.")
    unknown = set(content) - {"data"} - _EMBEDS_METADATA_KEYS[part_type]
    if unknown:
        raise ValueError(
            f"Unsupported '{part_type}' fields: {sorted(unknown)}; "
            f"allowed: {sorted(_EMBEDS_METADATA_KEYS[part_type])}.")
    # A JSON null on an allowed metadata key means the key is absent.
    metadata = {
        key: value
        for key, value in content.items() if key != "data" and value is not None
    }
    max_bytes = mm_data_tracker.multimodal_server_config.embeds_max_bytes
    mm_data_tracker.charge_embedding_payload(
        len(data),
        max_bytes,
        setting=MM_EMBEDS_MAX_BYTES_ENV,
        min_part_bytes=_MM_EMBEDS_MIN_PART_BYTES)
    slots = mm_data_tracker.embedding_decode_slots

    async def decode() -> Any:
        async with slots:
            tensor, archive_bytes = await async_load_base64_tensor_sized(
                data, max_bytes=max_bytes, max_abs=_MM_EMBEDS_MAX_ABS)
        # The whole decoded archive, which holds the whole storage even under
        # a smaller view of it.
        mm_data_tracker.charge_decoded_embedding(
            archive_bytes,
            max_bytes,
            setting=MM_EMBEDS_MAX_BYTES_ENV,
            min_part_bytes=_MM_EMBEDS_MIN_PART_BYTES)
        if not metadata:
            return tensor
        return {"mm_embeddings": tensor, **metadata}

    return decode()


def _make_media_io(
    modality: str,
    server_config: Optional[MultimodalServerConfig],
    request_kwargs: Optional[Dict[str, Dict[str, Any]]],
    *,
    processor: object | None = None,
) -> BaseMediaIO:
    """Construct a configured MediaIO instance for one modality on one request."""
    server_kwargs = (server_config.media_io_kwargs
                     if server_config else None) or {}
    request_kwargs = request_kwargs or {}
    media_io_cls = MEDIA_IO_REGISTRY.get(modality)
    if media_io_cls is None:
        raise ValueError(f"Unsupported modality {modality!r}. "
                         f"Registered modalities: {list(MEDIA_IO_REGISTRY)}")
    loader = media_io_cls.create(
        server_kwargs.get(modality),
        request_kwargs.get(modality),
    )
    return loader.sourced() if _identifies_media_items(processor) else loader


async def _load_request_media(media_io: BaseMediaIO, url: str) -> Any:
    """Load one media URL taken from a request.

    A local reference (`file://` URI or bare path) is read only from the
    directory allowed by `TRTLLM_MEDIA_ALLOWED_INPUT_DIR`, through
    `BaseMediaIO.async_load_allowed_local_file`: the file is opened once on
    the media executor and decoded through that open descriptor. The check
    runs when the load is awaited, so a request whose media is discarded
    unread is unaffected.
    """
    if is_local_media_url(url):
        return await media_io.async_load_allowed_local_file(url)
    return await media_io.with_base64_limit().async_load(url)


def _parse_chat_message_content_mm_part(
    part: ChatCompletionContentPartParam
) -> tuple[str, Union[str, dict[str, str], None]]:
    """Parse a single multimodal part of a chat message."""
    assert isinstance(part, dict)
    part_type = part.get("type", None)

    if isinstance(part_type, str) and part_type in MM_PARSER_MAP:
        return part_type, MM_PARSER_MAP[part_type](part)

    if not isinstance(part_type, str):
        raise ValueError("Invalid 'type' field in multimodal part.")
    return part_type, "unknown part_type content"


def parse_chat_message_content_part(
    part: ChatCompletionContentPartParam,
    mm_data_tracker: MultimodalDataTracker,
) -> str | MultimodalData | None:
    """Parse a single part of a chat message."""
    if isinstance(part, str):
        return part

    part_type, content = _parse_chat_message_content_mm_part(part)

    # A media or text part with no content is skipped with a warning; an
    # embeddings part without its object is rejected by its validator below.
    if (part_type in VALID_MESSAGE_CONTENT_MM_PART_TYPES and content is None
            and part_type not in ("image_embeds", "video_embeds")):
        logger.warning(
            "Skipping multimodal part '%s' (type: '%s') with empty / unparsable content.",
            part, part_type)
        return None

    if part_type == "text":
        return cast(str, content)

    if part_type == "image_url":
        str_content = cast(str, content)
        image_io = _make_media_io("image",
                                  mm_data_tracker._multimodal_server_config,
                                  mm_data_tracker.request_media_io_kwargs,
                                  processor=mm_data_tracker._processor)
        return MultimodalData(modality="image",
                              data=_load_request_media(image_io, str_content),
                              is_embedding=False)

    if part_type in ("image_embeds", "video_embeds"):
        return MultimodalData(modality=part_type.removesuffix("_embeds"),
                              data=_parse_embeds_part(part_type, content,
                                                      mm_data_tracker),
                              is_embedding=True)

    if part_type == "video_url":
        str_content = cast(str, content)
        video_io = _make_media_io("video",
                                  mm_data_tracker._multimodal_server_config,
                                  mm_data_tracker.video_media_io_kwargs())
        return MultimodalData(modality="video",
                              data=_load_request_media(video_io, str_content),
                              is_embedding=False)

    if part_type == "audio_url":
        str_content = cast(str, content)
        audio_io = _make_media_io("audio",
                                  mm_data_tracker._multimodal_server_config,
                                  mm_data_tracker.request_media_io_kwargs,
                                  processor=mm_data_tracker._processor)
        return MultimodalData(modality="audio",
                              data=_load_request_media(audio_io, str_content),
                              is_embedding=False)

    if part_type == "input_audio":
        dict_content = cast(dict, content)
        audio_data = dict_content.get("data")
        if not isinstance(audio_data, str) or not audio_data:
            raise ValueError(
                "input_audio part is missing a non-empty 'data' field with "
                "base64-encoded audio content.")
        # Rebuild the OpenAI `input_audio` shape as a `data:` URL so it
        # routes through the same loader path as `audio_url` parts.
        audio_format = dict_content.get("format", "")
        audio_url = f"data:audio/{audio_format};base64,{audio_data}"
        audio_io = _make_media_io("audio",
                                  mm_data_tracker._multimodal_server_config,
                                  mm_data_tracker.request_media_io_kwargs,
                                  processor=mm_data_tracker._processor)
        return MultimodalData(
            modality="audio",
            data=audio_io.with_base64_limit().async_load(audio_url),
            is_embedding=False)

    raise NotImplementedError(f"Unknown part type: {part_type}")


_MEDIA_PART_MODALITY: dict[str, str] = {
    "image_url": "image",
    "image_embeds": "image",
    "video_url": "video",
    "video_embeds": "video",
    "audio_url": "audio",
    "input_audio": "audio",
}


def _no_input_reason(model_type: str, modality: str) -> str:
    """Why a model of ``model_type`` cannot be given ``modality`` input."""
    if MULTIMODAL_PLACEHOLDER_REGISTRY.get_registered_modalities(model_type):
        return f"this model does not accept {modality} input"
    return "this model accepts text only"


def omitted_tool_media_note(part: Any, model_type: str) -> Optional[str]:
    """Return the omission note for a tool-result media part, or ``None``.

    Returns ``None`` when ``part`` is not a valid media part or when
    ``model_type`` accepts its modality. Otherwise returns the exact note
    :func:`_media_or_note` inserts on the chat path.
    """
    if not isinstance(part, dict):
        return None
    part_type = part.get("type")
    if not isinstance(part_type, str):
        return None
    modality = _MEDIA_PART_MODALITY.get(part_type)
    if modality is None or not isinstance(part.get(part_type), dict):
        return None
    content = MM_PARSER_MAP[part_type](part)
    if content is None:
        return None
    if part_type in ("input_audio", "image_embeds", "video_embeds"):
        if (not isinstance(content, dict)
                or not isinstance(content.get("data"), str)
                or not content["data"]):
            return None
    if MULTIMODAL_PLACEHOLDER_REGISTRY.is_valid(model_type, modality):
        return None
    return f"[{modality} omitted: {_no_input_reason(model_type, modality)}]"


def _media_or_note(role: str, media: MultimodalData,
                   model_type: str) -> Union[MultimodalData, str]:
    """Return ``media``, or a note in its place if the model cannot take it.

    The modalities a model takes are those it registers a placeholder for.
    In a tool result, media of any other modality is replaced by a note that
    says what was left out: the client's tool attached it, and the client
    sends the tool result again with every later request of the
    conversation, so refusing it would fail each of those requests. Media in
    any other message is refused.

    Raises:
        ValueError: The model cannot take the media's modality and ``role``
            is not ``"tool"``.
    """
    modality = media["modality"]
    if MULTIMODAL_PLACEHOLDER_REGISTRY.is_valid(model_type, modality):
        return media
    if asyncio.iscoroutine(media["data"]):
        # Close the unstarted load so it is not reported as never awaited.
        media["data"].close()
    reason = _no_input_reason(model_type, modality)
    if role != "tool":
        raise ValueError(f"The request carries {modality} input, but {reason} "
                         f"(model type {model_type!r}).")
    logger.warning_once(
        f"A tool result carries {modality} input, but {reason} (model type "
        f"{model_type!r}); the model is shown a note in its place. Later "
        "occurrences are not logged.",
        key=f"tool_result_{modality}_omitted")
    return f"[{modality} omitted: {reason}]"


def parse_chat_message_content_parts(
    role: str,
    parts: Iterable[ChatCompletionContentPartParam],
    mm_data_tracker: MultimodalDataTracker,
    keep_content_parts: bool = False,
    prompt_embeds_parts: Optional[list[ChatPromptEmbedsPart]] = None,
) -> ConversationMessage:
    """Parse multiple parts of a chat message.

    Builds both the flattened text (`content`) for backward compatibility and an ordered
    `content_parts` list that preserves the interleaved positions of text and media items.
    Media the model cannot take is handled by `_media_or_note`.
    `content_parts` is kept for text-only messages too when `keep_content_parts` is set.
    `prompt_embeds` parts render as markers and are appended to
    `prompt_embeds_parts`; with None they are refused.
    """
    text_parts: list[str] = []
    media_parts: list[MultimodalData] = []
    content_parts: list[Union[str, dict]] = []

    media_index = 0
    try:
        for part in parts:
            if isinstance(part,
                          dict) and part.get("type") == PROMPT_EMBEDS_PART_TYPE:
                if prompt_embeds_parts is None:
                    raise ValueError(
                        "prompt_embeds content parts are only accepted "
                        "by /v1/chat/completions.")
                # Rendered as a marker; the chat route replaces it with the rows.
                embeds_part = new_chat_part(part)
                prompt_embeds_parts.append(embeds_part)
                text_parts.append(embeds_part.marker)
                content_parts.append(embeds_part.marker)
                continue
            parse_res = parse_chat_message_content_part(part, mm_data_tracker)
            if parse_res and not isinstance(parse_res, str):
                parse_res = _media_or_note(role, parse_res,
                                           mm_data_tracker._model_type)
            if parse_res:
                if isinstance(parse_res, str):
                    text_parts.append(parse_res)
                    content_parts.append(parse_res)
                else:
                    media_parts.append(parse_res)
                    content_parts.append({
                        "type": parse_res["modality"],
                        "media_index": media_index,
                    })
                    media_index += 1
    except BaseException:
        close_pending_loads(media["data"] for media in media_parts)
        raise

    text_prompt = "\n".join(text_parts)

    result = ConversationMessage(role=role,
                                 content=text_prompt,
                                 media=media_parts)
    # Only include content_parts when media is present (to preserve
    # interleaved ordering for multimodal dispatch).
    if media_parts or keep_content_parts:
        result["content_parts"] = content_parts
    return result


def parse_chat_message_content(
    message: ChatCompletionMessageParam,
    mm_data_tracker: MultimodalDataTracker,
    lenient_tool_call_arguments: bool = False,
    keep_message_tools: bool = False,
    keep_text_parts: bool = False,
    raw_tool_call_arguments: bool = False,
    prompt_embeds_parts: Optional[list[ChatPromptEmbedsPart]] = None
) -> ConversationMessage:
    """Parse the content of a chat message.

    With `keep_text_parts`, a content list keeps its text parts as separate
    `content_parts` entries even without media, for renderers that encode each
    part on its own rather than the newline-joined `content`.

    With `raw_tool_call_arguments`, an assistant tool call keeps its
    `function.arguments` as the client sent them, for a renderer that parses
    them itself.
    """
    role = message["role"]
    content = message.get("content")
    is_part_list = content is not None and not isinstance(content, str)

    if content is None:
        content = []
    elif isinstance(content, str):
        content = [
            ChatCompletionContentPartTextParam(type="text", text=content)
        ]

    result = parse_chat_message_content_parts(
        role,
        content,
        mm_data_tracker,
        keep_content_parts=keep_text_parts and is_part_list,
        prompt_embeds_parts=prompt_embeds_parts,
    )
    try:
        if role == "assistant":
            result.update(
                _parse_assistant_message_content(message,
                                                 lenient_tool_call_arguments,
                                                 raw_tool_call_arguments))
        elif role == "tool":
            result.update(_parse_tool_message_content(message))
        elif keep_message_tools and role == "system" and message.get("tools"):
            # Message-level (dynamic) tool declarations: python-renderer chat
            # templates (kimi_k3) render these as an in-conversation tool
            # declare block at this message's position. Other models keep the
            # pre-existing behavior of silently ignoring the key.
            result["tools"] = message["tools"]
    except BaseException:
        close_pending_loads(media["data"] for media in result["media"])
        raise
    return result


# The below 2 models are for tau2-bench workarounds (see `_parse_fallback_tool_calls` for details).
class _FallbackFunctionCall(BaseModel):
    """Lenient, typed view of a tool call's `function` for the fallback path."""
    model_config = ConfigDict(extra="allow")

    name: str | None = None
    arguments: str | dict[str, Any] | None = None


class _FallbackToolCall(BaseModel):
    """Lenient, typed view of a single tool call for the fallback path."""
    model_config = ConfigDict(extra="allow")

    id: str | None = None
    type: str | None = None
    function: _FallbackFunctionCall


_FALLBACK_TOOL_CALLS_ADAPTER = TypeAdapter(list[_FallbackToolCall])


def _format_tool_call_error(errors: list[dict[str, Any]]) -> str:
    """Render the first Pydantic error for fallback tool calls as a client-facing message."""
    err = errors[0]
    loc = err.get("loc", ())
    index = loc[0] if loc and isinstance(loc[0], int) else 0
    error_type = err.get("type", "")
    # Path within the tool call, after the leading list index.
    field = ".".join(str(p) for p in loc[1:])
    target = f"tool_calls[{index}].{field}" if field else f"tool_calls[{index}]"

    if error_type == "missing":
        return f"{target} is required."
    # Pydantic's default message for these leaks the internal model name, so phrase the "value must
    # be an object" case explicitly.
    if error_type in ("model_type", "dict_type", "model_attributes_type"):
        return f"{target} must be an object."
    return f"{target} is invalid: {err.get('msg', 'validation error')}"


def _validate_fallback_tool_calls(
        tool_calls: list[Any]) -> list[dict[str, Any]]:
    """Re-validate raw, Pydantic-rejected tool calls from the openai_server through the model above.

    This keeps the tau2-bench leniency that motivated the raw-JSON fallback while restoring type
    safety: malformed input raises `ValueError` (mapped to HTTP 400 by the server) instead of
    crashing the handler with an opaque `KeyError` / `TypeError`/ `JSONDecodeError` from unvalidated
    dicts.
    """
    try:
        validated = _FALLBACK_TOOL_CALLS_ADAPTER.validate_python(tool_calls)
    except ValidationError as e:
        raise ValueError(_format_tool_call_error(e.errors())) from e
    # `exclude_unset` preserves the caller's original shape (e.g. omitted `id` / `type` are not
    # re-introduced), while `extra="allow"` keeps any additional fields the client sent.
    return [tc.model_dump(exclude_unset=True) for tc in validated]


def _normalize_tool_call_arguments(index: int,
                                   item: Any,
                                   lenient_json: bool = False,
                                   keep_raw: bool = False) -> dict[str, Any]:
    """Normalize `function.arguments` to the internal dict form.

    `keep_raw` leaves the arguments as given, for a renderer that parses them
    itself (mistral-common); `lenient_json` keeps an unparsable string as is.
    """
    item = dict(item)
    item["function"] = dict(item["function"])
    if keep_raw:
        return item

    arguments = item["function"].get("arguments")
    if arguments is None:
        item["function"]["arguments"] = {}
    elif isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as e:
            if lenient_json:
                # Keep the raw string: python-renderer templates (kimi_k3)
                # normalize unparsable arguments themselves and render them
                # verbatim as a JSON block, matching the reference tokenizer.
                return item
            raise ValueError(
                f"tool_calls[{index}].function.arguments must be valid JSON."
            ) from e
        if not isinstance(arguments, dict):
            raise ValueError(
                f"tool_calls[{index}].function.arguments must be a JSON object."
            )
        item["function"]["arguments"] = arguments
    elif isinstance(arguments, dict):
        item["function"]["arguments"] = arguments
    else:
        raise ValueError(
            f"tool_calls[{index}].function.arguments must be an object.")
    return item


def _parse_fallback_tool_calls(tool_calls: list[Any],
                               lenient_json: bool = False,
                               keep_raw: bool = False) -> list[dict[str, Any]]:
    """Parse raw tool-call lists accepted only by the tau2-bench fallback path.

    `openai_server.py` first attempts strict OpenAI request validation. Some tau2-bench requests
    send tool calls in a shape that fails that strict model, so the server falls back to parsing the
    raw JSON payload and passes a plain list here. Because that list has skipped Pydantic
    validation, keep the compatibility workaround contained in this helper and re-apply the minimum
    checks we rely on: each tool call and `function` must be object-shaped, malformed inputs should
    become client-facing `ValueError`s, and `function.arguments` must normalize to a JSON object.
    """
    tool_calls = _validate_fallback_tool_calls(tool_calls)
    return [
        _normalize_tool_call_arguments(index, item, lenient_json, keep_raw)
        for index, item in enumerate(tool_calls)
    ]


# Adapted from: https://github.com/vllm-project/vllm/blob/4574d48bab9c4e38b7c0a830eeefc8f0980e8c58/vllm/entrypoints/chat_utils.py#L1406
def _parse_assistant_message_content(message: Dict[str, Any],
                                     lenient_json: bool = False,
                                     keep_raw: bool = False) -> Dict[str, Any]:
    result = {}
    # Include reasoning if present for interleaved thinking.
    reasoning_content = message.get("reasoning")
    if reasoning_content is None:
        reasoning_content = message.get("reasoning_content")
    if reasoning_content is not None:
        result["reasoning_content"] = reasoning_content

    tool_calls = message.get("tool_calls")
    if tool_calls is not None:
        if isinstance(tool_calls, list):
            result["tool_calls"] = _parse_fallback_tool_calls(
                tool_calls, lenient_json, keep_raw)
        else:
            # The strict parse path delivers tool_calls as a single-use Pydantic `ValidatorIterator`
            # of already-validated OpenAI tool calls, so only materialize and normalize arguments.
            tool_calls = list(tool_calls)
            # Put the list back: the iterator is spent now, and the router forwards this same
            # request (or counts its tokens) after rendering it. A validation error still
            # surfaces from the `list()` above, so the raw-body fallback is unchanged.
            message["tool_calls"] = tool_calls
            result["tool_calls"] = [
                _normalize_tool_call_arguments(index, item, lenient_json,
                                               keep_raw)
                for index, item in enumerate(tool_calls)
            ]

    return result


def _parse_tool_message_content(message: Dict[str, Any]) -> Dict[str, Any]:
    result = {}
    if "tool_call_id" in message:
        result["tool_call_id"] = message["tool_call_id"]
    return result


def parse_chat_messages_coroutines(
    messages: List[ChatCompletionMessageParam],
    model_config: AutoConfig,
    multimodal_server_config: Optional[MultimodalServerConfig] = None,
    request_media_io_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
    model_type_override: Optional[str] = None,
    resolve_media: bool = True,
    prompt_embeds_parts: Optional[list[ChatPromptEmbedsPart]] = None,
    processor: Any = None,
    mm_processor_kwargs: Optional[dict[str, Any]] = None,
) -> Tuple[List[ConversationMessage], Coroutine[Any, Any, tuple[Optional[Dict[
        str, List[Any]]], Optional[Dict[str, List[Any]]]]], list[dict[str,
                                                                      int]]]:
    """Parse multiple chat messages and return conversation and coroutine.

    Multimodal items across all messages share one
    `MultimodalDataTracker` so they fetch and decode concurrently when
    the coroutine is awaited.

    Args:
        messages: Chat messages with text or multimodal parts.
        model_config: HF `AutoConfig`; selects the model's placeholder
            strategy via `MULTIMODAL_PLACEHOLDER_REGISTRY`.
        multimodal_server_config: Server-level multimodal config: the
            `--media_io_kwargs` decode options and the embeddings byte limit.
            None means no decode options and the default 256 MiB limit.
        request_media_io_kwargs: Per-request override merged per
            modality with the server default via `BaseMediaIO.create`.
        model_type_override: The model type to parse for, for a caller that
            has no `model_config` (the KV-aware router) but knows the type.
        resolve_media: When False the returned coroutine closes the
            pending loads instead of running them and yields
            `(None, None)`.
        prompt_embeds_parts: List that receives the `prompt_embeds` parts,
            in order, each rendered as its marker; None refuses such parts.
            Parts beside multimodal content are refused.

    Returns:
        `(conversation, mm_coroutine, mm_placeholder_counts)` where
        `mm_coroutine` yields `(mm_data, mm_embeddings)` when awaited
        and `mm_placeholder_counts` has one entry per message mapping
        placeholder string -> count.
    """
    conversation = []
    mm_placeholder_counts = []
    model_type = model_type_override or resolve_top_level_model_type(
        model_config)
    mm_data_tracker = MultimodalDataTracker(
        model_type,
        multimodal_server_config,
        request_media_io_kwargs=request_media_io_kwargs,
        charge_embeddings=resolve_media,
        processor=processor if resolve_media else None,
        mm_processor_kwargs=mm_processor_kwargs)

    # Determine content format to decide placeholder strategy.
    #
    # We intentionally check only the `MULTIMODAL_PLACEHOLDER_REGISTRY` here
    # (not `_resolve_content_format` / jinja AST detection) because:
    #
    # 1. The chat template string is not available at this stage - it is resolved later in
    #    `apply_chat_template` which has access to the tokenizer and processor.
    # 2. Defaulting to `STRING` when the registry has no entry is safe even if the template later
    #    turns out to be OPENAI-format. When multimodal data is present, `content_parts` is always
    #    populated (see `parse_chat_message_content_parts`), and `apply_chat_template`'s OPENAI
    #    path calls `_build_openai_content`, which reconstructs `conv["content"]` from
    #    `content_parts` - overwriting any STRING-style placeholders inserted here.
    # See also: `_resolve_content_format` (inputs/utils.py) for the full resolution used downstream.
    registry_format = MULTIMODAL_PLACEHOLDER_REGISTRY.get_content_format(
        model_type)
    if registry_format is not None:
        content_format = registry_format
    else:
        content_format = ContentFormat.STRING

    # How messages are parsed for this model (tool-call arguments kept
    # verbatim, message-level tool declarations) is stated by its serving
    # extension; the default extension keeps the strict parsing.
    serving_extension = get_serving_extension(model_type)
    native_mistral = model_type in NATIVE_MISTRAL_MODEL_TYPES
    current_media = []
    try:
        for msg in messages:
            parsed_msg = parse_chat_message_content(
                msg,
                mm_data_tracker,
                lenient_tool_call_arguments=serving_extension.
                lenient_tool_call_arguments,
                keep_message_tools=serving_extension.keeps_message_tools,
                keep_text_parts=native_mistral,
                raw_tool_call_arguments=native_mistral,
                prompt_embeds_parts=prompt_embeds_parts)
            conversation.append(parsed_msg)
            current_media = parsed_msg["media"]

            # Track placeholders added for this message only.
            msg_placeholder_counts = {}
            # Items added from here on are this message's.
            placeholder_order_start = mm_data_tracker.num_items()
            mm_data_tracker.next_message()
            if parsed_msg["media"]:
                for mdata in parsed_msg["media"]:
                    placeholder = mm_data_tracker.add_data(
                        mdata["modality"],
                        mdata["data"],
                        is_embedding=mdata["is_embedding"])
                    if placeholder:
                        msg_placeholder_counts[
                            placeholder] = msg_placeholder_counts.get(
                                placeholder, 0) + 1

            apply_mm_placeholders(
                model_type,
                parsed_msg,
                msg_placeholder_counts,
                mm_data_tracker,
                placeholder_order_start=placeholder_order_start,
                content_format=content_format)
            mm_placeholder_counts.append(msg_placeholder_counts)
    except BaseException:
        # Nothing will await the loads parked so far, nor this message's loads
        # that failed to register.
        close_pending_loads(media["data"] for media in current_media)
        mm_data_tracker.close_pending()
        raise

    # ``item_order`` is populated synchronously by ``add_data``, so it can
    # be returned directly (not through the coroutine).
    if prompt_embeds_parts and any(msg["media"] for msg in conversation):
        mm_data_tracker.close_pending()
        raise ValueError(
            "prompt_embeds parts cannot be combined with multimodal content.")
    mm_coroutine = (mm_data_tracker.retrieve_all_async()
                    if resolve_media else mm_data_tracker.discard_all_async())
    return (conversation, mm_coroutine, mm_placeholder_counts,
            mm_data_tracker.item_order())


def conversation_media(
        conversation: List[ConversationMessage]) -> List[MultimodalData]:
    """The media items of a parsed conversation, in message order."""
    return [
        item for message in conversation for item in message.get("media") or ()
    ]


def close_media_loads(conversation: List[ConversationMessage],
                      mm_coroutine: Awaitable[Any]) -> None:
    """Close the media loads of a parsed request before any has started.

    For a caller that rejects the request without awaiting `mm_coroutine`.
    Each item's load is a coroutine that only `mm_coroutine` starts, so
    closing them loads and decodes nothing, and Python reports none of them
    as never awaited.
    """
    if asyncio.iscoroutine(mm_coroutine):
        mm_coroutine.close()
    for item in conversation_media(conversation):
        if asyncio.iscoroutine(item["data"]):
            item["data"].close()


def reject_mixed_media(conversation: List[ConversationMessage],
                       mm_coroutine: Awaitable[Any]) -> None:
    """Reject raw media mixed with embeddings before loading either."""
    is_embedding = {
        item["is_embedding"]
        for item in conversation_media(conversation)
    }
    if is_embedding == {True, False}:
        close_media_loads(conversation, mm_coroutine)
        raise ValueError(
            "Passing 'multi_modal_data' and 'multi_modal_embeddings' at the same time is not supported."
        )


def make_tool_call_id(id_type: str = "random", func_name=None, idx=None):
    if id_type == "kimi_k2":
        return f"functions.{func_name}:{idx}"
    elif id_type == "mistral":
        # The ids mistral-common writes: nine ASCII letters or digits.
        alphabet = string.ascii_letters + string.digits
        return "".join(secrets.choice(alphabet) for _ in range(9))
    else:
        # by default return random
        return f"chatcmpl-tool-{uuid.uuid4().hex}"


# Adapted from
# https://github.com/vllm-project/vllm/blob/44b5ce956d3cf28841615a58c1c0873af87bcfe2/vllm/entrypoints/chat_utils.py
@lru_cache
def load_chat_template(
    chat_template: Path | str | None,
    *,
    is_literal: bool = False,
) -> str | None:
    if chat_template is None:
        return None

    if is_literal:
        if isinstance(chat_template, Path):
            raise TypeError(
                "chat_template is expected to be read directly from its value")

        return chat_template

    try:
        with open(chat_template) as f:
            return f.read()
    except OSError as e:
        if isinstance(chat_template, Path):
            raise

        JINJA_CHARS = "{}\n"
        if not any(c in chat_template for c in JINJA_CHARS):
            msg = (f"The supplied chat template ({chat_template}) "
                   f"looks like a file path, but it failed to be "
                   f"opened. Reason: {e}")
            raise ValueError(msg) from e

        # If opening a file fails, set chat template to be args to
        # ensure we decode so our escape are interpreted correctly
        return load_chat_template(chat_template, is_literal=True)
