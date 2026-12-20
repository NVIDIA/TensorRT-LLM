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
"""Serving extension for Ergo: how a named tool call sits beside the reasoning block."""

from typing import Any, Optional

from tensorrt_llm.sampling_params import GuidedDecodingParams
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
    ResponseFormat,
)
from tensorrt_llm.serve.parsers.tool.ergo_parser import ErgoToolParser
from tensorrt_llm.serve.serving_extensions import ServingExtension, register_serving_extension


@register_serving_extension(model_types=("ergo",), reasoning_parsers=("ergo",))
class ErgoServingExtension(ServingExtension):
    """Keep a named tool call out of Ergo's reasoning block.

    A named tool call is rendered with the block closed and constrained to one
    whole call. The `ergo` reasoning parser places a structured-output
    constraint (`ErgoReasoningParser.structured_output_format`).
    """

    def apply_chat_extensions(self, request: ChatCompletionRequest) -> None:
        """Render a named `tool_choice` with the reasoning block closed.

        The reply to a named call is constrained to the call from its first
        token (`forced_tool_call_decoding`), so it holds no reasoning whatever
        the request asks for. With `enable_thinking=False` the prompt ends with
        `<ctrl1><ctrl2>` and the call follows an empty block, as the model
        writes one. Left open, the block would hold the call: `<ctrl1><ctrl3>`.
        """
        if isinstance(request.tool_choice, ChatCompletionNamedToolChoiceParam):
            kwargs = dict(request.chat_template_kwargs or {})
            kwargs["enable_thinking"] = False
            request.chat_template_kwargs = kwargs

    def forced_tool_call_decoding(
        self,
        request: ChatCompletionRequest,
        tokenizer: Any,
        *,
        tool_parser: Optional[str],
        guided_decoding_backend: Optional[str],
    ) -> Optional[GuidedDecodingParams]:
        """The grammar of one whole call for a named `tool_choice`.

        It holds the frame as the model writes it,
        `<ctrl3>{"name":"X","arguments":ARGUMENTS}<ctrl4>`, with the arguments
        constrained to the tool's schema, and the `ergo` tool parser reads the
        call from the reply. The generic path instead writes the opening of the
        call into the prompt and admits the arguments only. The model closes a
        call with one token for both braces, `}}` or `"}}`, which that grammar
        refuses, so an argument that has no end of its own, a free string or a
        number, runs on to `max_tokens`.

        It applies when the server parses Ergo tool calls (`--tool_parser ergo`);
        with another parser a named call takes the generic path. The grammar is
        a structural tag, so the server must run the xgrammar backend.
        """
        if tool_parser != "ergo" or not isinstance(
            request.tool_choice, ChatCompletionNamedToolChoiceParam
        ):
            return None
        if guided_decoding_backend != "xgrammar":
            raise ValueError("Ergo named tool calls require guided_decoding_backend='xgrammar'.")
        name = request.tool_choice.function.name
        tool = next((tool for tool in request.tools or [] if tool.function.name == name), None)
        if tool is None:
            raise ValueError(f"Named tool {name!r} is not declared in tools.")
        frame = ErgoToolParser().structure_info()(name)
        call = {
            "type": "tag",
            "begin": frame.begin,
            "content": {
                "type": "json_schema",
                "json_schema": tool.function.parameters or {"type": "object"},
            },
            "end": frame.end,
        }
        structural_tag = ResponseFormat(type="structural_tag", format=call)
        return GuidedDecodingParams(
            structural_tag=structural_tag.model_dump_json(by_alias=True, exclude_none=True)
        )
