# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from typing import Any, Optional

from .base import (BaseReasoningParser, ReasoningParserResult,
                   _trailing_partial_marker)
from .registry import register_reasoning_parser


@register_reasoning_parser("glm", reasoning_at_start=True)
@register_reasoning_parser("glm45")
@register_reasoning_parser("glm47", reasoning_at_start=True)
@register_reasoning_parser("glm_moe_dsa",
                           reasoning_at_start=True,
                           model_types=('glm_moe_dsa', ))
class GlmReasoningParser(BaseReasoningParser):
    """Reasoning parser for the GLM family.

    GLM-4.7 and GLM-5 templates prefill `<think>` (`reasoning_at_start`), or
    close the block when `enable_thinking` is false; GLM-5.3 prefills `<think>`
    either way. GLM-4.5/4.6 (`glm45`) do not prefill `<think>`; the model
    opens the block at the start of its output. A rendered prompt that ends in
    `<think>` or `</think>` sets the mode, whatever `enable_thinking` says.

    The block ends at the first `</think>`, or at a `<tool_call>` opened
    before it; a later `<think>` is text. A `</think>` before any content, or
    directly before the first `<tool_call>`, closes the block again and is
    dropped. Text from the first `<tool_call>` on is kept verbatim, except
    for the `</think>` still owed by a block that a call ended: the first one
    outside a call (a call runs from `<tool_call>` to its `</tool_call>`) is
    dropped.
    """

    resolves_thinking_from_prompt = True
    reasoning_start = "<think>"
    reasoning_end = "</think>"
    _tool_call_start = "<tool_call>"
    _tool_call_end = "</tool_call>"

    def __init__(self,
                 *,
                 reasoning_at_start: bool = False,
                 chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        super().__init__(chat_template_kwargs=chat_template_kwargs)
        # `enable_thinking` is the mode read off the rendered prompt when the
        # server could read it, else the request's; false means the prompt
        # closed the block.
        if not (chat_template_kwargs or {}).get("enable_thinking", True):
            reasoning_at_start = False
        self.reasoning_at_start = reasoning_at_start
        # "start": the block may still open after leading whitespace;
        # "closed": the block ended and no content followed yet;
        # "call" and "owed": a call ended the block, which still owes its
        # `</think>`, and the text is inside a call or between calls.
        self._state = "reasoning" if reasoning_at_start else "start"
        self._buffer = ""

    def structured_output_format(
        self, content: dict[str, Any],
        chat_template_kwargs: Optional[dict[str,
                                            Any]]) -> Optional[dict[str, Any]]:
        """Omit the opener when `enable_thinking` says the prompt opened it.

        The server sets `enable_thinking` from the rendered prompt when it can.
        """
        kwargs = chat_template_kwargs if isinstance(chat_template_kwargs,
                                                    dict) else {}
        if self.reasoning_at_start and kwargs.get("enable_thinking") is True:
            return self._reasoning_sequence(content, prefilled=True)
        return super().structured_output_format(content, chat_template_kwargs)

    def parse(self, text: str) -> ReasoningParserResult:
        # The whole text as one delta to a fresh parser, so both paths agree.
        parser = GlmReasoningParser(reasoning_at_start=self.reasoning_at_start)
        result, tail = parser.parse_delta(text), parser.finish()
        result.content += tail.content
        result.reasoning_content += tail.reasoning_content
        return result

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        data, self._buffer = self._buffer + delta_text, ""
        content, reasoning = [], []
        while data:
            state = self._state
            if state == "tool_calls":
                content.append(data)
                break
            if state == "call":
                close = data.find(self._tool_call_end)
                if close == -1:
                    cut = len(data) - _trailing_partial_marker(
                        data, self._tool_call_end)
                    content.append(data[:cut])
                    self._buffer = data[cut:]
                    break
                close += len(self._tool_call_end)
                content.append(data[:close])
                data = data[close:]
                self._state = "owed"
                continue
            if state == "start":
                stripped = data.lstrip()
                if stripped.startswith(self.reasoning_start):
                    data = stripped[len(self.reasoning_start):]
                    self._state = "reasoning"
                elif self.reasoning_start.startswith(stripped):
                    self._buffer = data
                    break
                else:
                    self._state = "closed"
                continue
            out = reasoning if state == "reasoning" else content
            end = data.find(self.reasoning_end)
            call = data.find(self._tool_call_start)
            if call != -1 and (end == -1 or call < end):
                out.append(data[:call])
                if state in ("reasoning", "owed"):
                    # The call ends the block, which still owes `</think>`.
                    opened = call + len(self._tool_call_start)
                    content.append(data[call:opened])
                    data = data[opened:]
                    self._state = "call"
                    continue
                # Everything from the first tool call on is content.
                content.append(data[call:])
                self._state = "tool_calls"
                break
            if end == -1:
                cut = len(data) - _trailing_partial_marker(
                    data, self.reasoning_end, self._tool_call_start)
                out.append(data[:cut])
                self._buffer = data[cut:]
                if cut and state == "closed":
                    self._state = "content"
                break
            out.append(data[:end])
            rest = data[end + len(self.reasoning_end):]
            if state == "owed":
                # The `</think>` the block owed: drop it.
                self._state = "tool_calls"
                data = rest
                continue
            if state == "reasoning":
                self._state = "closed"
            elif end:
                self._state = "content"
            if self._state == "closed" or rest.startswith(
                    self._tool_call_start):
                # The tag ends the block or closes it again: drop it.
                data = rest
            elif self._tool_call_start.startswith(rest):
                # Hold the tag until it is known whether a tool call follows.
                self._buffer = data[end:]
                break
            else:
                content.append(self.reasoning_end)
                data = rest
        return ReasoningParserResult(content="".join(content),
                                     reasoning_content="".join(reasoning))

    def finish(self) -> ReasoningParserResult:
        remaining, self._buffer = self._buffer, ""
        if self._state == "reasoning":
            return ReasoningParserResult(reasoning_content=remaining)
        return ReasoningParserResult(content=remaining)
