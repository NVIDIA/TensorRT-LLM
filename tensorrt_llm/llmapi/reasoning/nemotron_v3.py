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

from .base import ReasoningParserResult
from .deepseek_r1 import DeepSeekR1Parser
from .registry import register_reasoning_parser


@register_reasoning_parser("nemotron-v3",
                           model_types=('nemotron_h', 'nemotron_h_puzzle',
                                        'nemotron_h_omni', 'nemotron4',
                                        'nemotron4_text'))
@register_reasoning_parser("nano-v3")
@register_reasoning_parser("k-exaone",
                           prefilled_template=False,
                           model_types=('exaone_moe', ))
class NemotronV3ReasoningParser(DeepSeekR1Parser):
    """Reasoning parser for Nemotron Nano v3.

    If the model is with reasoning (default behavior), `reasoning_at_start` is `True` and the
    starting response is parsed into `reasoning_content`.
    When the model is without reasoning, `reasoning_at_start` is `False` so the response is parsed
    into `content` fields.

    The `enable_thinking` flag is read from `chat_template_kwargs`.
    """

    resolves_thinking_from_prompt = True
    reasoning_start = "<think>"
    reasoning_end = "</think>"

    def __init__(self,
                 *,
                 reasoning_at_start: bool = True,
                 prefilled_template: bool = True,
                 chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        self._prefilled_template = prefilled_template
        self._force_nonempty_content = False
        if isinstance(chat_template_kwargs, dict):
            reasoning_at_start = chat_template_kwargs.get(
                "enable_thinking", reasoning_at_start)
            self._force_nonempty_content = chat_template_kwargs.get(
                "force_nonempty_content", False) is True
        super().__init__(reasoning_at_start=reasoning_at_start,
                         chat_template_kwargs=chat_template_kwargs)
        self._tool_call_start = "<tool_call>"
        # Workaround: the model sometimes does not send closing think tags
        # which affects downstream applications. This is addressed by
        # optionally accumulating reasoning tokens and returning them as
        # content at the end of streaming.
        self._accumulated_reasoning = ""
        self._found_closing_tag = False

    def _maybe_swap_content(
            self, result: ReasoningParserResult) -> ReasoningParserResult:
        """When force_nonempty_content is set and content is empty, move
        reasoning_content into content so the response always has content.

        Whitespace-only content (e.g. a newline after the closing think tag) is
        treated as empty so the swap still runs (NVBug 6060281)."""
        content = result.content or ""
        if self._force_nonempty_content and not content.strip(
        ) and result.reasoning_content:
            return ReasoningParserResult(content=result.reasoning_content,
                                         reasoning_content="")
        return result

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        """End reasoning at the first closing marker or tool-call opener."""
        buffered = self._buffer + delta_text
        tool_idx = buffered.find(self._tool_call_start)
        end_idx = buffered.find(self.reasoning_end)
        if self.in_reasoning and tool_idx != -1 and (end_idx == -1
                                                     or tool_idx < end_idx):
            self._buffer = ""
            self.in_reasoning = False
            reasoning = buffered[:tool_idx]
            content = buffered[tool_idx:]
            if self._force_nonempty_content:
                self._found_closing_tag = True
                self._accumulated_reasoning = ""
            return ReasoningParserResult(content=content,
                                         reasoning_content=reasoning)

        pending = ""
        if self.in_reasoning and end_idx == -1 and tool_idx == -1:
            for size in range(
                    min(len(buffered),
                        len(self._tool_call_start) - 1), 0, -1):
                if buffered.endswith(self._tool_call_start[:size]):
                    pending = buffered[-size:]
                    self._buffer = ""
                    delta_text = buffered[:-size]
                    break
        was_in_reasoning = self.in_reasoning
        result = super().parse_delta(delta_text)
        self._buffer += pending
        if self._force_nonempty_content:
            if result.reasoning_content:
                self._accumulated_reasoning += result.reasoning_content
            if was_in_reasoning and not self.in_reasoning:
                self._found_closing_tag = True
                self._accumulated_reasoning = ""
        return result

    def finish(self) -> ReasoningParserResult:
        """Called when the stream ends.

        If no closing think tag was found and force_nonempty_content is
        set, returns the full accumulated reasoning as content so the
        response is never empty. If no closing tag was found and
        force_nonempty_content is not set, returns any remaining buffer
        as reasoning_content since we are still in reasoning mode.

        If the closing tag was already found (or reasoning was never
        entered), flushes any remaining buffer as content.

        A buffer holding exactly a complete tag is a delimiter rather than
        model output, so it is discarded."""
        remaining = self._buffer
        self._buffer = ""
        if remaining in (self.reasoning_start, self.reasoning_end):
            remaining = ""
        if self.in_reasoning and not self._found_closing_tag:
            if self._force_nonempty_content:
                all_content = self._accumulated_reasoning + remaining
                self._accumulated_reasoning = ""
                self.in_reasoning = False
                return ReasoningParserResult(content=all_content)
            self._accumulated_reasoning = ""
            self.in_reasoning = False
            if remaining:
                return ReasoningParserResult(reasoning_content=remaining)
            return ReasoningParserResult()
        if remaining:
            return ReasoningParserResult(content=remaining)
        return ReasoningParserResult()

    def parse(self, text: str) -> ReasoningParserResult:
        start = 0 if self.reasoning_at_start else text.find(
            self.reasoning_start)
        if start != -1:
            if not self.reasoning_at_start:
                start += len(self.reasoning_start)
            tool_idx = text.find(self._tool_call_start, start)
            end_idx = text.find(self.reasoning_end, start)
            if tool_idx != -1 and (end_idx == -1 or tool_idx < end_idx):
                return self._maybe_swap_content(
                    ReasoningParserResult(
                        content=text[tool_idx:],
                        reasoning_content=text[start:tool_idx]))
        return self._maybe_swap_content(super().parse(text))

    def structured_output_format(
            self, content: dict[str, Any],
            chat_template_kwargs: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """Place the constraint after the reasoning block for Nemotron templates.

        When ``enable_thinking`` is explicitly set, the rendered template has
        already emitted ``<think>`` (True) or ``<think></think>`` (False). When
        omitted, keep the default forced ``<think>...</think>`` wrapper until
        the server resolves the rendered prompt.
        """
        if not self._prefilled_template:
            return super().structured_output_format(content,
                                                    chat_template_kwargs)
        kwargs = chat_template_kwargs or {}
        if kwargs.get("enable_thinking") is None:
            return self._reasoning_sequence(content)
        if not kwargs["enable_thinking"]:
            return None
        return self._reasoning_sequence(content, prefilled=True)
