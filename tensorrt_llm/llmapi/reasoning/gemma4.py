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


@register_reasoning_parser("gemma4", model_types=('gemma4', ))
class Gemma4ReasoningParser(BaseReasoningParser):
    r"""Reasoning parser for Gemma 4.

    Gemma 4 emits reasoning inside a channel block delimited by the
    ``<|channel>`` and ``<channel|>`` special tokens, e.g.::

        <|channel>thought
        REASONING_CONTENT<channel|>VISIBLE_CONTENT

    When the chat template is rendered with ``enable_thinking=False``, the
    server prefills ``<|channel>thought\n<channel|>`` so the model emits
    content directly without a reasoning block. When ``enable_thinking=True``,
    the model decides when to open/close the channel and may emit multiple
    channel blocks interleaved with content.

    Because ``<|channel>`` / ``<channel|>`` are registered special tokens in
    the Gemma 4 tokenizer, ``needs_raw_special_tokens = True`` directs the
    serving layer to disable ``skip_special_tokens`` so the delimiters appear
    in the decoded text stream even when no tools are attached.
    """

    needs_raw_special_tokens = True
    omit_chat_eos = True
    CHANNEL_OPEN = "<|channel>"
    CHANNEL_CLOSE = "<channel|>"
    reasoning_start = CHANNEL_OPEN
    reasoning_end = CHANNEL_CLOSE
    reasoning_at_start = False

    def __init__(self,
                 *,
                 chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        super().__init__(chat_template_kwargs=chat_template_kwargs)
        self.in_reasoning = False
        self._buffer = ""

    def structured_output_format(
        self, content: dict[str, Any],
        chat_template_kwargs: Optional[dict[str,
                                            Any]]) -> Optional[dict[str, Any]]:
        r"""Place the constraint after the reasoning channel only when thinking is enabled.

        Gemma 4's stock chat template defaults ``enable_thinking`` to false and
        already closes an empty ``<|channel>thought\n<channel|>`` block in the
        prompt unless ``enable_thinking`` is truthy.
        """
        if not (isinstance(chat_template_kwargs, dict)
                and bool(chat_template_kwargs.get("enable_thinking"))):
            return None
        return self._reasoning_sequence(content)

    def parse(self, text: str) -> ReasoningParserResult:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            open_idx = text.find(self.CHANNEL_OPEN, i)
            if open_idx == -1:
                content_parts.append(text[i:])
                break
            content_parts.append(text[i:open_idx])
            body_start = open_idx + len(self.CHANNEL_OPEN)
            close_idx = text.find(self.CHANNEL_CLOSE, body_start)
            if close_idx == -1:
                # Unterminated channel: remainder is reasoning.
                reasoning_parts.append(text[body_start:])
                i = n
                break
            reasoning_parts.append(text[body_start:close_idx])
            i = close_idx + len(self.CHANNEL_CLOSE)
        return ReasoningParserResult(
            content="".join(content_parts),
            reasoning_content="".join(reasoning_parts),
        )

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        self._buffer += delta_text
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        while True:
            if not self.in_reasoning:
                idx = self._buffer.find(self.CHANNEL_OPEN)
                if idx == -1:
                    hold = _trailing_partial_marker(self._buffer,
                                                    self.CHANNEL_OPEN)
                    emit_len = len(self._buffer) - hold
                    content_parts.append(self._buffer[:emit_len])
                    self._buffer = self._buffer[emit_len:]
                    break
                content_parts.append(self._buffer[:idx])
                self._buffer = self._buffer[idx + len(self.CHANNEL_OPEN):]
                self.in_reasoning = True
            else:
                idx = self._buffer.find(self.CHANNEL_CLOSE)
                if idx == -1:
                    hold = _trailing_partial_marker(self._buffer,
                                                    self.CHANNEL_CLOSE)
                    emit_len = len(self._buffer) - hold
                    reasoning_parts.append(self._buffer[:emit_len])
                    self._buffer = self._buffer[emit_len:]
                    break
                reasoning_parts.append(self._buffer[:idx])
                self._buffer = self._buffer[idx + len(self.CHANNEL_CLOSE):]
                self.in_reasoning = False
        return ReasoningParserResult(
            content="".join(content_parts),
            reasoning_content="".join(reasoning_parts),
        )

    def finish(self) -> ReasoningParserResult:
        remaining = self._buffer
        self._buffer = ""
        if not remaining:
            return ReasoningParserResult()
        if self.in_reasoning:
            return ReasoningParserResult(reasoning_content=remaining)
        return ReasoningParserResult(content=remaining)
