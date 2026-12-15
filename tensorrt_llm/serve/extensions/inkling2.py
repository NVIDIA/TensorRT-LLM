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
"""Serving extension for Inkling 2 checkpoints (`model_type == "inkling2"`).

Routes a request-level `reasoning_effort` to the Inkling 2 chat template and normalizes every
serve-derived effort onto the names the template accepts.

The template reads its thinking-effort level from the `reasoning_effort` kwarg only: a number from
0 to 0.99, or one of the names below. It rejects any other string, and without the kwarg it thinks
at 0.9.
"""

from typing import Any, Optional

from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest
from tensorrt_llm.serve.serving_extensions import ServingExtension, register_serving_extension

#: The names in the chat template's `effort_map`, from `none` (no thinking) to `max`. The protocol
#: efforts are all among them, so the serve forwards a known name lower-cased and drops anything
#: else, which leaves the template's default.
INKLING2_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})


def normalize_inkling2_effort(effort: Any) -> Optional[str]:
    """Map an API-level effort (str or enum) onto an Inkling 2 effort name, or None."""
    value = getattr(effort, "value", effort)
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    return value if value in INKLING2_EFFORTS else None


@register_serving_extension(model_types=("inkling2",))
class Inkling2ServingExtension(ServingExtension):
    """Request-field to chat-template-kwarg derivation for Inkling 2."""

    def normalize_reasoning_effort(self, effort: str) -> Optional[str]:
        return normalize_inkling2_effort(effort)

    def apply_chat_extensions(self, request: ChatCompletionRequest) -> None:
        """Route a request-level `reasoning_effort` to the template kwargs.

        A top-level `reasoning_effort`, the field OpenAI-compatible clients send, is derived into
        the template kwargs only when the client set it: the field's pydantic default is never
        derived. A `chat_template_kwargs.reasoning_effort` the client wrote wins and is forwarded
        untouched.

        A `reasoning_effort` kwarg the serve itself injected is normalized in place. The Anthropic
        adapter forwards `output_config.effort` this way and lists it in
        `injected_chat_template_kwargs`.

        With no effort at all, an injected `enable_thinking=False` (the Anthropic adapter's
        `thinking: {type: "disabled"}`) selects `none`, since the template reads no
        `enable_thinking`. A derived effort is listed as injected too, so a template that does
        not read it drops it instead of rejecting the request.
        """
        kwargs = request.chat_template_kwargs
        injected = list(request.injected_chat_template_kwargs or ())
        if kwargs and "reasoning_effort" in kwargs and "reasoning_effort" in injected:
            kwargs = dict(kwargs)
            normalized = normalize_inkling2_effort(kwargs["reasoning_effort"])
            if normalized is None:
                del kwargs["reasoning_effort"]
            else:
                kwargs["reasoning_effort"] = normalized
            request.chat_template_kwargs = kwargs

        kwargs = request.chat_template_kwargs or {}
        if "reasoning_effort" in kwargs:
            # The client's own kwarg, or one injected and normalized above.
            return
        if "reasoning_effort" in request.model_fields_set and request.reasoning_effort is not None:
            effort = normalize_inkling2_effort(request.reasoning_effort)
        elif kwargs.get("enable_thinking") is False and "enable_thinking" in injected:
            effort = "none"
        else:
            return
        if effort is None:
            return
        request.chat_template_kwargs = {**kwargs, "reasoning_effort": effort}
        request.injected_chat_template_kwargs = [*injected, "reasoning_effort"]
