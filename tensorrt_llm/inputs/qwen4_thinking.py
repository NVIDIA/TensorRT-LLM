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
"""Thinking controls of the Qwen4 chat renderer.

Qwen4 checkpoints such as Qwen4-35B-A3B ship their own tokenizer
(``tokenization_qwen4.py``, class ``Qwen4Tokenizer``), whose Python
``apply_chat_template`` renders the chat without a Jinja template. It takes
three keyword arguments and rejects every other one:

- ``enable_thinking``: ``True``, ``False`` or ``None``;
- ``reasoning_effort``: ``"off"``, ``"low"``, ``"high"``, ``"xhigh"`` or ``None``;
- ``preserve_thinking``: ``True``, ``False`` or ``None``.

It also rejects a pair that contradicts itself, for example
``enable_thinking=False`` with ``reasoning_effort="high"``.

Clients name these controls in many ways: OpenAI efforts (``minimal``,
``medium``), Kimi and Anthropic efforts (``none``, ``max``), a ``thinking``
switch, or a number between 0 and 1. :func:`normalize_qwen4_chat_template_kwargs`
maps all of them onto the three arguments the renderer accepts.
"""

import inspect
from typing import Any, Mapping, Optional

from tensorrt_llm.logger import logger

#: The efforts the Qwen4 renderer accepts.
QWEN4_REASONING_EFFORTS = ("off", "low", "high", "xhigh")

#: API effort (lower-cased) -> Qwen4 effort. ``medium`` has no Qwen4 level and
#: takes ``high``, the renderer's default.
QWEN4_EFFORT_ALIASES = {
    "none": "off",
    "off": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "ultra": "xhigh",
    "max": "xhigh",
}

#: The keyword arguments the Qwen4 renderer reads.
QWEN4_CHAT_TEMPLATE_KWARGS = ("enable_thinking", "reasoning_effort", "preserve_thinking")


def normalize_qwen4_reasoning_effort(effort: Any) -> str:
    """Map one effort value onto the Qwen4 levels.

    Accepts the names in :data:`QWEN4_EFFORT_ALIASES` (any case, or an enum
    whose value is one of them) and a number in [0, 1]: 0 turns thinking off,
    below 1/3 is ``low``, below 2/3 is ``high`` and the rest is ``xhigh``.

    Raises:
        ValueError: for any other value.
    """
    value = getattr(effort, "value", effort)
    if isinstance(value, str):
        normalized = QWEN4_EFFORT_ALIASES.get(value.strip().lower())
        if normalized is not None:
            return normalized
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if 0 <= value <= 1:
            if value == 0:
                return "off"
            if value < 1 / 3:
                return "low"
            return "high" if value < 2 / 3 else "xhigh"
    raise ValueError(
        f"Unsupported reasoning_effort {effort!r} for this model; expected one "
        f"of {sorted(QWEN4_EFFORT_ALIASES)} or a number in [0, 1]."
    )


def thinking_switch(value: Any, key: str) -> Optional[bool]:
    """``True``/``False``/``None`` from a ``thinking`` or ``enable_thinking`` value.

    ``thinking`` may also be an object such as ``{"type": "disabled"}``.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, Mapping) and value.get("type") in ("enabled", "disabled"):
        return value["type"] == "enabled"
    raise ValueError(
        f"Unsupported {key} value {value!r}; expected true, false"
        + (' or {"type": "enabled" | "disabled"}' if key == "thinking" else "")
    )


def normalize_qwen4_chat_template_kwargs(kwargs: Optional[Mapping[str, Any]]) -> dict:
    """Map chat-template kwargs onto the three the Qwen4 renderer accepts.

    - ``reasoning_effort`` is normalized with
      :func:`normalize_qwen4_reasoning_effort`.
    - ``thinking`` (a bool or ``{"type": ...}``) stands for ``enable_thinking``
      when that is absent; when both are given, ``enable_thinking`` wins.
    - Thinking off: ``enable_thinking=False`` or an effort of ``off``. With
      thinking off, a higher effort is dropped with a warning, because the
      explicit switch says what the client wants.
    - An effort above ``off`` turns thinking on.
    - ``enable_thinking=True`` with an effort of ``off`` contradicts itself
      and raises ``ValueError``.
    - Other keys are dropped with a warning: the renderer would reject them.

    Returns a new dict holding only the keys that are set.
    """
    kwargs = dict(kwargs or {})
    unknown = sorted(set(kwargs) - set(QWEN4_CHAT_TEMPLATE_KWARGS) - {"thinking"})
    if unknown:
        logger.warning(
            f"The Qwen4 chat renderer reads only {list(QWEN4_CHAT_TEMPLATE_KWARGS)}; "
            f"ignoring chat_template_kwargs {unknown}."
        )
    enable = thinking_switch(kwargs.get("enable_thinking"), "enable_thinking")
    if enable is None:
        enable = thinking_switch(kwargs.get("thinking"), "thinking")
    effort = kwargs.get("reasoning_effort")
    if effort is not None:
        effort = normalize_qwen4_reasoning_effort(effort)

    if enable is False:
        if effort not in (None, "off"):
            logger.warning(
                f"Thinking is off; ignoring reasoning_effort {kwargs['reasoning_effort']!r}."
            )
        effort = "off"
    elif effort == "off":
        if enable is True:
            raise ValueError(
                "enable_thinking=true contradicts a reasoning_effort that turns "
                f"thinking off ({kwargs['reasoning_effort']!r})."
            )
        enable = False
    elif effort is not None:
        enable = True

    normalized = {}
    if enable is not None:
        normalized["enable_thinking"] = enable
    if effort is not None:
        normalized["reasoning_effort"] = effort
    preserve = kwargs.get("preserve_thinking")
    if preserve is not None:
        if not isinstance(preserve, bool):
            raise ValueError(
                f"Unsupported preserve_thinking value {preserve!r}; expected true or false."
            )
        normalized["preserve_thinking"] = preserve
    return normalized


def is_qwen4_tokenizer(tokenizer: Any) -> bool:
    """Whether ``tokenizer`` (or the Hugging Face tokenizer it wraps) is ``Qwen4Tokenizer``.

    The class comes with the checkpoint as remote code, so it is recognised by
    its name and by the ``reasoning_effort`` argument of its
    ``apply_chat_template``.
    """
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
