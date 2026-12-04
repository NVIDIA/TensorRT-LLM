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
"""Serving extension for Qwen4 checkpoints (``model_type == "qwen4_exp"``).

A Qwen4 checkpoint that ships its own tokenizer (``Qwen4Tokenizer``, for
example Qwen4-35B-A3B) renders chats with that tokenizer's Python renderer,
which reads thinking only from ``enable_thinking`` / ``reasoning_effort`` /
``preserve_thinking`` (see :mod:`tensorrt_llm.inputs.qwen4_thinking`). This
extension derives those kwargs from the OpenAI-style request fields and
normalizes them, so that every way a client asks for a thinking mode works:

- the top-level ``reasoning_effort`` (``none``, ``off``, ``minimal``, ``low``,
  ``medium``, ``high``, ``xhigh``, ``max``, ``ultra`` or a number in [0, 1]);
- the ``thinking`` object (``{"type": "disabled"}``, or ``"enabled"`` with an
  effort);
- ``chat_template_kwargs`` with the same names and values, or ``thinking`` as
  a bool or object.

The normalized ``enable_thinking`` also tells the reasoning parser whether the
prompt closed the think block.

Checkpoints of the same model type that render with a Jinja template (for
example Qwen3.8-Flash-Next, whose template has the levels ``xhigh``, ``medium``
and ``low``) keep the generic path: the extension leaves their requests alone.
"""

from typing import Any, Optional

from tensorrt_llm.inputs.qwen4_thinking import (
    is_qwen4_tokenizer,
    normalize_qwen4_chat_template_kwargs,
    normalize_qwen4_reasoning_effort,
    thinking_switch,
)
from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest
from tensorrt_llm.serve.serving_extensions import ServingExtension, register_serving_extension


def renders_with_qwen4_tokenizer(res: Any, chat_template: Optional[str] = None) -> bool:
    """Whether ``res`` renders chats with the checkpoint's ``Qwen4Tokenizer``.

    ``chat_template`` is the request-level template, if any: one replaces the
    tokenizer's renderer.
    """
    tokenizer = getattr(res, "tokenizer", None)
    if tokenizer is None or not is_qwen4_tokenizer(tokenizer):
        return False
    # Deferred: the input utilities pull in the model loader.
    from tensorrt_llm.inputs.utils import uses_tokenizer_native_renderer

    inner = getattr(tokenizer, "tokenizer", tokenizer)
    template = chat_template or getattr(res, "default_chat_template", None)
    return uses_tokenizer_native_renderer(inner, getattr(res, "processor", None), template)


def qwen4_chat_template_kwargs(request: ChatCompletionRequest) -> dict:
    """The thinking kwargs for ``request``, from every place a client can set them.

    Precedence, highest first; each source sets only what no source above it set:

    1. ``chat_template_kwargs`` the client wrote;
    2. the ``thinking`` object (its ``effort`` only while enabled);
    3. the top-level ``reasoning_effort``, only when the client set it (the
       field's schema default is not a request).

    An effort from (2) or (3) that contradicts a switch set above it (an
    effort above ``off`` with thinking disabled, or ``off`` with it enabled) is
    dropped rather than rejected: the client did not write both. The result is
    normalized with :func:`normalize_qwen4_chat_template_kwargs`.
    """
    client = dict(request.chat_template_kwargs or {})
    switch = thinking_switch(client.get("enable_thinking"), "enable_thinking")
    if switch is None:
        switch = thinking_switch(client.get("thinking"), "thinking")

    derived: dict[str, Any] = {}
    if request.thinking is not None and switch is None:
        switch = request.thinking.type != "disabled"
        derived["enable_thinking"] = switch

    effort = None
    if (
        request.thinking is not None
        and request.thinking.type == "enabled"
        and request.thinking.effort is not None
    ):
        effort = request.thinking.effort
    elif "reasoning_effort" in request.model_fields_set and request.reasoning_effort is not None:
        effort = getattr(request.reasoning_effort, "value", request.reasoning_effort)
    if effort is not None and "reasoning_effort" not in client:
        turns_off = normalize_qwen4_reasoning_effort(effort) == "off"
        if switch is None or turns_off != switch:
            derived["reasoning_effort"] = effort
    return normalize_qwen4_chat_template_kwargs({**derived, **client})


@register_serving_extension(model_types=("qwen4_exp",))
class Qwen4ServingExtension(ServingExtension):
    """Thinking controls for Qwen4 checkpoints rendered by their own tokenizer."""

    def apply_chat_extensions_with_resources(
        self, request: ChatCompletionRequest, res: Any
    ) -> None:
        """Derive and normalize the thinking kwargs (see :func:`qwen4_chat_template_kwargs`).

        Raises ``ValueError`` (a 400 on the routes) for an effort the model has
        no level for, or for ``chat_template_kwargs`` that turn thinking on and
        off at once.
        """
        if not renders_with_qwen4_tokenizer(res, request.chat_template):
            return
        kwargs = qwen4_chat_template_kwargs(request)
        added = set(kwargs) - set(request.chat_template_kwargs or ())
        request.chat_template_kwargs = kwargs
        if added:
            # Kwargs the serve derived rather than the client wrote.
            request.injected_chat_template_kwargs = sorted(
                {*(request.injected_chat_template_kwargs or ()), *added} & set(kwargs)
            )
