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
import json
from typing import List

from tensorrt_llm.logger import logger
from tensorrt_llm.serve.openai_protocol import ChatCompletionToolsParam as Tool
from tensorrt_llm.serve.tool_parser.core_types import (
    StreamingParseResult,
    StructureInfo,
    _GetInfoFunc,
)
from tensorrt_llm.serve.tool_parser.qwen3_tool_parser import Qwen3ToolParser


class KExaoneToolParser(Qwen3ToolParser):
    """Tool parser for K-EXAONE.

    K-EXAONE writes the same JSON call object as Qwen3, but with no newline
    inside the tags, as its chat template renders past calls::

        <tool_call>{"name": "get_weather", "arguments": {"city": "Seoul"}}</tool_call>
    """

    def __init__(self):
        super().__init__()
        self.bot_token = "<tool_call>"  # nosec B105
        self.eot_token = "</tool_call>"  # nosec B105

    def _frame_start(self, text: str) -> int:
        """Return the index of the first opening tag that starts a real frame.

        An opening tag inside a string of a leading JSON value is quoted text,
        not a frame. Return -1 when every opening tag so far is quoted.
        """
        body = text.lstrip()
        lead = len(text) - len(body)
        if body[:1] not in ("{", "["):
            return text.find(self.bot_token)
        depth = 0
        in_string = False
        escaped = False
        for i, char in enumerate(body):
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif body.startswith(self.bot_token, i):
                return lead + i
            elif char in "{[":
                depth += 1
            elif char in "}]":
                depth -= 1
                if depth == 0:
                    return text.find(self.bot_token, lead + i + 1)
        return -1

    def _has_wrapped_frame(self, text: str) -> bool:
        # Keep buffering a bare JSON call that quotes the opening tag, instead
        # of streaming its prefix as content.
        return self._frame_start(text) != -1

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        if self.bot_token not in text:
            return super().detect_and_parse(text, tools)

        # A bare JSON call (no tag) can carry the opening tag inside a string
        # argument, so only a tag outside the leading JSON value starts a frame.
        bare_calls = []
        stripped = text.strip()
        if stripped[:1] in ("{", "["):
            try:
                bare, _end = json.JSONDecoder().raw_decode(stripped)
            except json.JSONDecodeError:
                bare = None
            if isinstance(bare, (dict, list)):
                bare_items = bare if isinstance(bare, list) else [bare]
                bare_calls = self.parse_base_json(
                    [item for item in bare_items if isinstance(item, dict)], tools
                )
        idx = self._frame_start(text)
        if idx == -1:
            return StreamingParseResult(normal_text="" if bare_calls else text, calls=bare_calls)

        # Decode each JSON call before looking for the closing tag, so a
        # "</tool_call>" inside a string argument does not end the call.
        normal_text = text[:idx].strip()
        decoder = json.JSONDecoder()
        calls = []
        while idx != -1:
            start = idx + len(self.bot_token)
            body = text[start:]
            offset = len(body) - len(body.lstrip())
            try:
                parsed_call, end = decoder.raw_decode(body, offset)
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse JSON part: {body}, JSON parse error: {str(e)}")
                idx = text.find(self.bot_token, start)
                continue
            close = text.find(self.eot_token, start + end)
            if close == -1 or text[start + end : close].strip():
                idx = text.find(self.bot_token, start)
                continue
            idx = text.find(self.bot_token, close + len(self.eot_token))
            # Only JSON objects are calls; skip null, numbers, strings and
            # non-object list items instead of failing the whole response.
            items = parsed_call if isinstance(parsed_call, list) else [parsed_call]
            objects = [item for item in items if isinstance(item, dict)]
            if len(objects) < len(items):
                logger.warning(f"Skipping tool call values that are not JSON objects: {body}")
            calls.extend(self.parse_base_json(objects, tools))
        if not calls and bare_calls:
            return StreamingParseResult(normal_text="", calls=bare_calls)
        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin='<tool_call>{"name": "' + name + '", "arguments": ',
            end="}</tool_call>",
            trigger="<tool_call>",
        )
