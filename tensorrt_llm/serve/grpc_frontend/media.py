# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Extract chat message media URL/data-URI references for engine-side media loading."""

from __future__ import annotations

from collections.abc import Iterable, MutableMapping

__all__ = ["chat_media_references"]


def chat_media_references(messages: Iterable[MutableMapping[str, object]]) -> dict[str, list[str]]:
    """Return media references of chat messages, grouped by modality in placeholder order.

    Each modality's list is ordered the same way ``parse_chat_messages_coroutines``
    numbers items of that modality, so ``mm_item_order`` indexes it directly.
    A message's content parts may be a single-pass iterator; they are materialized
    into a list and stored back on the message so messages can be parsed again.

    Raises:
        ValueError: A part carries precomputed image embeddings (``image_embeds``),
            an ``input_audio`` part is missing non-empty base64 ``data``, or a media
            part's URL is not a string.
    """
    from tensorrt_llm.serve.chat_utils import MM_PARSER_MAP, VALID_MESSAGE_CONTENT_MM_PART_TYPES

    references: dict[str, list[str]] = {}
    for message in messages:
        content = message.get("content")
        if content is None or isinstance(content, str) or not isinstance(content, Iterable):
            continue
        parts = list(content)
        message["content"] = parts
        for part in parts:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if not isinstance(part_type, str) or part_type not in MM_PARSER_MAP:
                continue
            value = MM_PARSER_MAP[part_type](part)  # type: ignore[arg-type]
            if part_type == "text" or (
                value is None and part_type in VALID_MESSAGE_CONTENT_MM_PART_TYPES
            ):
                continue
            if part_type == "image_embeds":
                raise ValueError(
                    "image embeddings (image_embeds) cannot be sent as raw media references"
                )
            if part_type == "input_audio":
                if not isinstance(value, dict):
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
                references.setdefault("audio", []).append(
                    f"data:audio/{value.get('format', '')};base64,{data}"
                )
                continue
            if not isinstance(value, str):
                raise ValueError(f"{part_type} must give its url as a string")
            modality = part_type.removesuffix("_url")
            references.setdefault(modality, []).append(value)
    return references
