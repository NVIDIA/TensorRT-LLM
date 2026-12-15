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
"""Serving extension for Ergo: how a constrained reply sits beside the reasoning block."""

from typing import Any, Dict, Optional

from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
)
from tensorrt_llm.serve.serving_extensions import ServingExtension, register_serving_extension


@register_serving_extension(model_types=("ergo",), reasoning_parsers=("ergo",))
class ErgoServingExtension(ServingExtension):
    """Keep a constrained reply out of Ergo's reasoning block.

    A named tool call is rendered with the block closed, and a structured-output
    constraint starts after it.
    """

    def apply_chat_extensions(self, request: ChatCompletionRequest) -> None:
        """Render a named `tool_choice` with the reasoning block closed.

        A named call writes `<ctrl3>{"name":"X","arguments":` after the generation
        prompt and constrains the output to the arguments, so the reply holds no
        reasoning whatever the request asks for. With `enable_thinking=False` the
        prompt ends with `<ctrl1><ctrl2><ctrl3>`, a call after an empty block, as
        the model writes one. Left open, the block would hold the call:
        `<ctrl1><ctrl3>`.
        """
        if isinstance(request.tool_choice, ChatCompletionNamedToolChoiceParam):
            kwargs = dict(request.chat_template_kwargs or {})
            kwargs["enable_thinking"] = False
            request.chat_template_kwargs = kwargs

    def structured_output_format(
        self, content: Dict[str, Any], chat_template_kwargs: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Start the constraint where the content starts.

        The generation prompt ends with `<ctrl1>`, so the output starts inside
        the reasoning block and the constraint follows the `<ctrl2>` that
        closes it. With `enable_thinking=False` the prompt ends with
        `<ctrl1><ctrl2>`, the output is content from its first token, and the
        raw grammar applies from there.
        """
        if (chat_template_kwargs or {}).get("enable_thinking") is False:
            return None
        return {
            "type": "sequence",
            "elements": [
                {"type": "tag", "begin": "", "content": {"type": "any_text"}, "end": "<ctrl2>"},
                content,
            ],
        }
