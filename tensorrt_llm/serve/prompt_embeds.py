# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``prompt_embeds`` on the OpenAI routes: request parts and payload decoding.

Completions take ``prompt_embeds`` as one or more base64 ``torch.save`` payloads,
each a whole prompt of ``[L, hidden_size]`` rows. Chat takes a content part
``{"type": "prompt_embeds", "prompt_embeds": {"data": <base64>}}``, or vLLM's
``{"type": "prompt_embeds", "data": <base64>}``: the part renders as a unique
marker, and ``serve.render.prompt_embeds`` turns each marker into a run of
placeholder ids whose positions take the part's rows.

Tensor payloads from clients are untrusted, so the server accepts them only when
started with ``--enable_prompt_embeds``. Decoding is bounded by
``TRTLLM_PROMPT_EMBEDS_MAX_BYTES`` per request, read once at server startup,
and runs off the event loop.
"""

import sys
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Sequence

import torch

from tensorrt_llm.inputs.prompt_embeds import PLACEHOLDER_TOKEN_ID  # noqa: F401 (re-exported)
from tensorrt_llm.inputs.utils import base64_char_limit, load_base64_tensor_sized
from tensorrt_llm.serve import envs

if TYPE_CHECKING:
    from starlette.requests import Request
    from transformers import PretrainedConfig

PROMPT_EMBEDS_PART_TYPE = "prompt_embeds"

PROMPT_EMBEDS_MAX_BYTES_ENV = "TRTLLM_PROMPT_EMBEDS_MAX_BYTES"
DEFAULT_PROMPT_EMBEDS_MAX_BYTES = 16 * 1024 * 1024

DISABLED_MESSAGE = "prompt_embeds requires the server to be started with --enable_prompt_embeds."


@dataclass(frozen=True)
class ChatPromptEmbedsPart:
    """One ``prompt_embeds`` content part of a chat message.

    Attributes:
        marker: Unique text the part renders as in the chat template.
        data: The part's base64 ``torch.save`` payload, still encoded.
    """

    marker: str
    data: str


def byte_limit_from_env(value: Optional[str], env: str, default: int) -> int:
    """Return the byte limit ``value`` of environment variable ``env``, else ``default``.

    Servers call this at startup, so a bad value fails the launch.

    Raises:
        ValueError: The limit is not a positive integer of at most
            ``sys.maxsize``.
    """
    limit = default
    if value is not None:
        try:
            limit = int(value)
        except ValueError:
            limit = 0
    if type(limit) is not int or not 0 < limit <= sys.maxsize:
        source = env if value is not None else f"The default for {env}"
        raise ValueError(
            f"{source} must be a positive integer byte count of at most {sys.maxsize}, "
            f"got {value if value is not None else limit!r}."
        )
    return limit


def prompt_embeds_max_bytes() -> int:
    """Return the per-request limit on decoded ``prompt_embeds`` bytes."""
    return byte_limit_from_env(
        envs.TRTLLM_PROMPT_EMBEDS_MAX_BYTES,
        PROMPT_EMBEDS_MAX_BYTES_ENV,
        DEFAULT_PROMPT_EMBEDS_MAX_BYTES,
    )


def new_chat_part(part: dict[str, Any]) -> ChatPromptEmbedsPart:
    """Validate a ``prompt_embeds`` content part without decoding it."""
    if "data" in part and PROMPT_EMBEDS_PART_TYPE in part:
        raise ValueError("A prompt_embeds content part takes data or prompt_embeds.data, not both.")
    body = part.get(PROMPT_EMBEDS_PART_TYPE)
    data = body.get("data") if isinstance(body, dict) else part.get("data")
    if not isinstance(data, str) or not data:
        raise ValueError(
            "A prompt_embeds content part needs data (or prompt_embeds.data): a "
            "base64 torch.save of a [num_tokens, hidden_size] tensor."
        )
    return ChatPromptEmbedsPart(marker=f"<|prompt_embeds:{uuid.uuid4().hex}|>", data=data)


def decode_prompt_embeds(
    payloads: Sequence[str],
    *,
    max_bytes: int,
    hidden_size: Optional[int] = None,
) -> list[torch.Tensor]:
    """Decode a request's ``prompt_embeds`` payloads under one byte budget.

    Blocking; run it off the event loop.

    Args:
        payloads: Base64 ``torch.save`` payloads, each a ``[rows, hidden]`` tensor.
        max_bytes: Limit on the decoded bytes of all payloads together.
        hidden_size: Expected row width, when the server knows it.

    Returns:
        The tensors, in payload order.
    """
    num_chars = sum(len(p) for p in payloads)
    if num_chars > base64_char_limit(max_bytes, num_chars, len(payloads)):
        raise ValueError(
            f"prompt_embeds payloads exceed the {max_bytes}-byte request limit "
            f"({PROMPT_EMBEDS_MAX_BYTES_ENV})."
        )
    tensors = []
    remaining = max_bytes
    for index, payload in enumerate(payloads):
        if remaining <= 0:
            raise ValueError(
                f"prompt_embeds payloads exceed the {max_bytes}-byte request limit "
                f"({PROMPT_EMBEDS_MAX_BYTES_ENV})."
            )
        # Charge the whole decoded archive, which holds the whole storage even
        # under a smaller view of it.
        tensor, archive_bytes = load_base64_tensor_sized(payload, max_bytes=remaining)
        remaining -= archive_bytes
        if tensor.dim() != 2:
            raise ValueError(
                f"prompt_embeds[{index}] must have shape [num_tokens, hidden_size], "
                f"got {tuple(tensor.shape)}."
            )
        if tensor.shape[0] == 0:
            raise ValueError(f"prompt_embeds[{index}] has no rows.")
        if tensor.shape[1] == 0:
            # An empty storage would otherwise leave the row count unbounded.
            raise ValueError(f"prompt_embeds[{index}] has no columns.")
        if hidden_size is not None and tensor.shape[1] != hidden_size:
            raise ValueError(
                f"prompt_embeds[{index}] has hidden size {tensor.shape[1]}; the "
                f"model expects {hidden_size}."
            )
        tensors.append(tensor)
    return tensors


def model_hidden_size(model_config: Optional["PretrainedConfig"]) -> Optional[int]:
    """Return the text model's hidden size from a Hugging Face config, if known."""
    if model_config is None:
        return None
    get_text_config = getattr(model_config, "get_text_config", None)
    text_config = get_text_config() if callable(get_text_config) else model_config
    hidden_size = getattr(text_config, "hidden_size", None)
    return hidden_size if isinstance(hidden_size, int) else None


def has_prompt_embeds_parts(messages: Any) -> bool:
    """Whether any raw chat message carries a ``prompt_embeds`` content part."""
    for message in messages or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == PROMPT_EMBEDS_PART_TYPE
            for part in content
        ):
            return True
    return False


async def raw_body_has_prompt_embeds(raw_request: Optional["Request"]) -> bool:
    """Whether the raw chat body carries a ``prompt_embeds`` part.

    Validated messages can hide content behind a single-pass iterator (e.g. a
    tool message with ``tool_call_id``), so the raw JSON is checked as well;
    the request already parsed it, and ``Request.json`` returns that parse. A
    request without a readable body counts as having none.
    """
    if raw_request is None:
        return False
    try:
        body = await raw_request.json()
    except (ValueError, RuntimeError):
        return False
    return isinstance(body, dict) and has_prompt_embeds_parts(body.get("messages"))
