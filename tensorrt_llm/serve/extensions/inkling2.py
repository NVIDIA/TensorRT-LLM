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

from typing import Optional

from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest
from tensorrt_llm.serve.serving_extensions import ServingExtension, register_serving_extension

#: The names in the chat template's `effort_map`, from `none` (no thinking) to `max`. The protocol
#: efforts are all among them, so the serve forwards a known name lower-cased and drops anything
#: else, which leaves the template's default.
INKLING2_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})


def normalize_inkling2_effort(effort: object) -> Optional[str]:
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
        """Set the template's `reasoning_effort` kwarg from the request's reasoning controls.

        A `chat_template_kwargs.reasoning_effort` that the client wrote wins and stays verbatim.
        Otherwise the extension takes the first effort of these:
        - An injected `enable_thinking=False` selects `none`. The Anthropic adapter injects it for
          `thinking: {type: "disabled"}`, and the template reads no `enable_thinking`.
        - The extension normalizes an injected `reasoning_effort`, such as the Anthropic
          `output_config.effort`. It removes an unknown name, so the template default applies.
        - A top-level `reasoning_effort` counts only when the client set it. The extension never
          derives the field's pydantic default.

        The extension lists a derived effort in `injected_chat_template_kwargs`. The unused-kwargs
        guard exempts injected keys, so a template that reads no effort ignores the kwarg.
        """
        kwargs = dict(request.chat_template_kwargs or {})
        injected = list(request.injected_chat_template_kwargs or ())
        if "reasoning_effort" in kwargs and "reasoning_effort" not in injected:
            return
        effort = None
        if kwargs.get("enable_thinking") is False and "enable_thinking" in injected:
            effort = "none"
        elif "reasoning_effort" in kwargs:
            effort = normalize_inkling2_effort(kwargs.pop("reasoning_effort"))
        if (
            effort is None
            and "reasoning_effort" in request.model_fields_set
            and request.reasoning_effort is not None
        ):
            effort = normalize_inkling2_effort(request.reasoning_effort)
        if effort is not None:
            kwargs["reasoning_effort"] = effort
            if "reasoning_effort" not in injected:
                injected.append("reasoning_effort")
        if kwargs != (request.chat_template_kwargs or {}):
            request.chat_template_kwargs = kwargs
            request.injected_chat_template_kwargs = injected
