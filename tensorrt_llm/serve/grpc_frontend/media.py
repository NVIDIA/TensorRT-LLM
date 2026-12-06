# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Extract chat message media URL/data-URI references for engine-side media loading."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, MutableMapping

__all__ = ["chat_media_references"]

_AUDIO_FORMAT_RE = re.compile(r"^[A-Za-z0-9.+-]{1,32}$")
_URL_PART_TYPES = frozenset({"image_url", "video_url", "audio_url"})


def _normalize_part(part: object) -> dict[str, object] | None:
    """Copy a chat content part (mapping or Pydantic/attr object) into a plain dict."""
    if isinstance(part, Mapping):
        raw: dict[str, object] = dict(part)
    else:
        model_dump = getattr(part, "model_dump", None)
        if callable(model_dump):
            dumped = model_dump()
            raw = dict(dumped) if isinstance(dumped, Mapping) else None
        else:
            raw = None
        if raw is None:
            part_type = getattr(part, "type", None)
            if not isinstance(part_type, str):
                return None
            raw = {"type": part_type}
            for key in (
                "text",
                "image_url",
                "video_url",
                "audio_url",
                "input_audio",
                "image_embeds",
            ):
                if hasattr(part, key):
                    raw[key] = getattr(part, key)
    return raw


def _as_mapping(value: object) -> Mapping[str, object] | None:
    if isinstance(value, Mapping):
        return value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, Mapping):
            return dumped
    return None


def chat_media_references(messages: Iterable[object]) -> dict[str, list[str]]:
    """Return media references of chat messages, grouped by modality in placeholder order.

    Each modality's list is ordered the same way ``parse_chat_messages_coroutines``
    numbers items of that modality, so ``mm_item_order`` indexes it directly.
    A mutable message's single-pass content iterator is materialized into a list so
    messages can be parsed again; read-only mappings and model objects are never
    mutated in place.

    Raises:
        ValueError: A part carries precomputed image embeddings (``image_embeds``),
            an ``input_audio`` part is missing non-empty base64 ``data`` or has an
            invalid ``format``, or a media part's URL is not a string.
    """
    from tensorrt_llm.serve.chat_utils import MM_PARSER_MAP, VALID_MESSAGE_CONTENT_MM_PART_TYPES

    references: dict[str, list[str]] = {}
    for message in messages:
        if isinstance(message, Mapping):
            content = message.get("content")
        else:
            content = getattr(message, "content", None)
        if content is None or isinstance(content, str) or not isinstance(content, Iterable):
            continue
        if isinstance(content, list):
            parts = content
        else:
            parts = list(content)
            if isinstance(message, MutableMapping):
                message["content"] = parts
        for raw_part in parts:
            part = _normalize_part(raw_part)
            if part is None:
                continue
            part_type = part.get("type")
            if not isinstance(part_type, str) or part_type not in MM_PARSER_MAP:
                continue
            if part_type == "text":
                continue
            if part_type in _URL_PART_TYPES:
                nested = part.get(part_type)
                if nested is None:
                    continue
                nested_map = _as_mapping(nested)
                if nested_map is not None:
                    value: object = nested_map.get("url")
                elif hasattr(nested, "url"):
                    value = getattr(nested, "url")
                else:
                    raise ValueError(f"{part_type} must give its url as a string")
            elif part_type == "image_embeds":
                nested = part.get("image_embeds")
                if nested is None:
                    continue
                nested_map = _as_mapping(nested)
                if nested_map is not None:
                    value = nested_map.get("data")
                elif hasattr(nested, "data"):
                    value = getattr(nested, "data")
                else:
                    value = None
            elif part_type == "input_audio":
                nested = part.get("input_audio")
                if nested is None:
                    continue
                nested_map = _as_mapping(nested)
                if nested_map is not None:
                    value = dict(nested_map)
                elif hasattr(nested, "data"):
                    value = {
                        "data": getattr(nested, "data", None),
                        "format": getattr(nested, "format", ""),
                    }
                else:
                    value = nested
            else:
                value = MM_PARSER_MAP[part_type](part)  # type: ignore[arg-type]
            if value is None and part_type in VALID_MESSAGE_CONTENT_MM_PART_TYPES:
                continue
            if part_type == "image_embeds":
                raise ValueError(
                    "image embeddings (image_embeds) cannot be sent as raw media references"
                )
            if part_type == "input_audio":
                if not isinstance(value, Mapping):
                    raise ValueError(
                        "input_audio part is missing a non-empty 'data' field with "
                        "base64-encoded audio content."
                    )
                data = value.get("data")
                if not isinstance(data, str) or not data:
                    raise ValueError(
                        "input_audio part is missing a non-empty 'data' field with "
                        "base64-encoded audio content."
                    )
                fmt_raw = value.get("format", "")
                if fmt_raw is None:
                    fmt = ""
                elif isinstance(fmt_raw, str):
                    fmt = fmt_raw
                else:
                    raise ValueError(
                        f"input_audio 'format' must be a string, got {type(fmt_raw).__name__}"
                    )
                if fmt and not _AUDIO_FORMAT_RE.fullmatch(fmt):
                    raise ValueError(f"input_audio 'format' contains invalid characters: {fmt!r}")
                references.setdefault("audio", []).append(f"data:audio/{fmt};base64,{data}")
                continue
            if not isinstance(value, str):
                raise ValueError(f"{part_type} must give its url as a string")
            modality = part_type.removesuffix("_url")
            references.setdefault(modality, []).append(value)
    return references
