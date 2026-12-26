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
"""Thinking-control normalization for ``Qwen4Tokenizer``."""

import inspect
from typing import Any, Mapping, Optional

from tensorrt_llm.logger import logger

QWEN4_EFFORT_ALIASES: dict[str, str] = {
    "none": "off",
    "off": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}

QWEN4_CHAT_TEMPLATE_KWARGS: tuple[str, ...] = (
    "enable_thinking",
    "reasoning_effort",
    "preserve_thinking",
)


def normalize_qwen4_reasoning_effort(effort: Any) -> str:
    """Map an API reasoning effort string or enum onto Qwen4's ``off/low/high/xhigh``."""
    value = getattr(effort, "value", effort)
    if isinstance(value, str):
        normalized = QWEN4_EFFORT_ALIASES.get(value.strip().lower())
        if normalized is not None:
            return normalized
    raise ValueError(
        f"Unsupported reasoning_effort {effort!r}; expected one of {sorted(QWEN4_EFFORT_ALIASES)}."
    )


def _bool_option(value: Any, key: str) -> Optional[bool]:
    if value is None or isinstance(value, bool):
        return value
    raise ValueError(f"Unsupported {key} value {value!r}; expected true or false.")


def normalize_qwen4_chat_template_kwargs(kwargs: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Normalize chat-template kwargs to ``enable_thinking``, ``reasoning_effort``, ``preserve_thinking``."""
    raw = dict(kwargs or {})
    unknown = sorted(set(raw) - set(QWEN4_CHAT_TEMPLATE_KWARGS) - {"thinking"})
    if unknown:
        logger.warning(
            f"Qwen4Tokenizer reads only {list(QWEN4_CHAT_TEMPLATE_KWARGS)}; "
            f"ignoring chat_template_kwargs {unknown}."
        )

    enable = _bool_option(raw.get("enable_thinking"), "enable_thinking")
    if enable is None:
        enable = _bool_option(raw.get("thinking"), "thinking")
    effort = raw.get("reasoning_effort")
    if effort is not None:
        effort = normalize_qwen4_reasoning_effort(effort)

    if enable is False:
        if effort not in (None, "off"):
            logger.warning(
                f"Thinking is off; ignoring reasoning_effort {raw['reasoning_effort']!r}."
            )
        effort = "off"
    elif effort == "off":
        if enable is True:
            raise ValueError(
                f"enable_thinking=true contradicts reasoning_effort={raw['reasoning_effort']!r}."
            )
        enable = False
    elif effort is not None:
        enable = True

    normalized: dict[str, Any] = {}
    if enable is not None:
        normalized["enable_thinking"] = enable
    if effort is not None:
        normalized["reasoning_effort"] = effort
    preserve = _bool_option(raw.get("preserve_thinking"), "preserve_thinking")
    if preserve is not None:
        normalized["preserve_thinking"] = preserve
    return normalized


def resolve_qwen4_thinking_enabled(kwargs: Optional[Mapping[str, Any]]) -> bool:
    """Resolve whether Qwen4 thinking is enabled from normalized or raw chat-template kwargs.

    An explicit boolean ``enable_thinking`` (including the prompt-resolved mode set by the server)
    takes precedence over ``thinking`` and ``reasoning_effort``. Defaults to ``True``.
    """
    if not kwargs:
        return True
    enable = kwargs.get("enable_thinking")
    if isinstance(enable, bool):
        return enable
    thinking = kwargs.get("thinking")
    if isinstance(thinking, bool):
        return thinking
    effort = kwargs.get("reasoning_effort")
    if effort is not None:
        try:
            return normalize_qwen4_reasoning_effort(effort) != "off"
        except ValueError:
            return True
    return True


def is_qwen4_tokenizer(tokenizer: Any) -> bool:
    """Return whether ``tokenizer`` (or its wrapped HF tokenizer) is ``Qwen4Tokenizer``."""
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    cls = type(tokenizer)
    if cls.__name__ != "Qwen4Tokenizer":
        return False
    render = getattr(cls, "apply_chat_template", None)
    if render is None:
        return False
    try:
        return "reasoning_effort" in inspect.signature(render).parameters
    except (TypeError, ValueError):
        return False
