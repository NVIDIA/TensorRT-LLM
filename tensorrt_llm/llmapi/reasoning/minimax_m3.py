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


@register_reasoning_parser("minimax_m3",
                           model_types=('minimax_m3', 'minimax_m3_vl'))
class MiniMaxM3ReasoningParser(DeepSeekR1Parser):
    """Reasoning parser for MiniMax-M3.

    The M3 chat template (``]<]minimax[>[`` family) renders the assistant
    turn in one of two shapes:

    * With reasoning::

          <mm:think>{reasoning}</mm:think>{content}

    * Without reasoning (a bare ``</mm:think>`` sentinel marks where the
      visible content starts; the template prefills it when thinking is
      disabled, and in adaptive mode the model generates it)::

          </mm:think>{content}

    Which shape the model produces depends on how the prompt was rendered:
    with thinking enabled the template prefills ``<mm:think>`` into the
    prompt, so the output opens inside the reasoning block with no opening
    tag; with thinking disabled it prefills ``</mm:think>``, so the output is
    all content; in adaptive mode (the template default) it prefills nothing
    and the model emits ``<mm:think>`` or the bare sentinel first. The parser
    takes its mode from the one the server resolved off the rendered prompt
    (relayed as ``enable_thinking``), falls back to ``thinking_mode`` when
    nothing was resolved, and otherwise starts outside reasoning. Both tags
    are delimiters and never appear in the result; text before an opening tag
    is content; an opening tag without a closing tag is reasoning cut off by
    the token limit. ``parse`` and ``parse_delta`` agree for every chunking.
    """

    resolves_thinking_from_prompt = True
    reasoning_start = "<mm:think>"
    reasoning_end = "</mm:think>"
    # The template's generation prompt is ``bos_token ~ 'ai' ~ '\\n'``.
    _assistant_header = "]~b]ai"

    @classmethod
    def resolve_unmarked_prompt(cls, tail: str) -> Optional[bool]:
        # Adaptive mode prefills nothing after the header, so the output
        # starts outside reasoning. Any other unmarked tail, such as a custom
        # template that prefills text after ``<mm:think>``, carries no mode the
        # tail can read and is left to ``thinking_mode``.
        if tail.endswith(cls._assistant_header):
            return False
        return None

    def __init__(self,
                 *,
                 chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        kwargs = chat_template_kwargs or {}
        # The server overwrites `enable_thinking` with the mode resolved from
        # the rendered prompt, so it wins over `thinking_mode`, which decides
        # only when nothing was resolved. The Responses path's bare `thinking`
        # is ignored because the template never reads it.
        resolved = kwargs.get("enable_thinking")
        thinking_mode = kwargs.get("thinking_mode")
        if resolved is not None:
            prefilled_open = resolved is True
        elif thinking_mode is not None:
            prefilled_open = thinking_mode == "enabled"
        else:
            prefilled_open = False
        super().__init__(reasoning_at_start=prefilled_open,
                         chat_template_kwargs=chat_template_kwargs)
        self.reasoning_start = "<mm:think>"
        self.reasoning_end = "</mm:think>"

    def parse(self, text: str) -> ReasoningParserResult:
        if self.reasoning_at_start:
            # The prompt ends with the opening tag, so the output begins
            # inside the reasoning block.
            text = self.reasoning_start + text
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            start_idx = text.find(self.reasoning_start, i)
            end_idx = text.find(self.reasoning_end, i)
            if start_idx != -1 and (end_idx == -1 or start_idx < end_idx):
                content_parts.append(text[i:start_idx])
                body_start = start_idx + len(self.reasoning_start)
                close_idx = text.find(self.reasoning_end, body_start)
                if close_idx == -1:
                    # An opening tag with no closing tag is reasoning cut off
                    # (e.g. by max_tokens); streaming reports it as reasoning.
                    reasoning_parts.append(text[body_start:])
                    break
                reasoning_parts.append(text[body_start:close_idx])
                i = close_idx + len(self.reasoning_end)
            elif end_idx != -1:
                # A closing tag with no opening tag is the empty-reasoning
                # sentinel: a delimiter, dropped; what follows is parsed by
                # the same rules.
                content_parts.append(text[i:end_idx])
                i = end_idx + len(self.reasoning_end)
            else:
                content_parts.append(text[i:])
                break
        if not reasoning_parts:
            return ReasoningParserResult(content="".join(content_parts))
        return self._create_reasoning_end_result("".join(content_parts),
                                                 "".join(reasoning_parts))

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        # Outside a reasoning block the inherited parser only looks for the
        # opening tag, so a bare ``</mm:think>`` sentinel would leak into the
        # content; it drops text that precedes an opening tag in the same
        # delta although it reports that text as content when it arrives on
        # its own; and it only withholds a partial tag when the whole delta
        # is one. Resolve these iteratively so streaming matches ``parse`` for
        # every chunking and any number of blocks without recursion limits.
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        remaining = delta_text
        while True:
            if self.in_reasoning:
                res = super().parse_delta(remaining)
                if res.reasoning_content:
                    reasoning_parts.append(res.reasoning_content)
                if not self.in_reasoning and res.content:
                    remaining = res.content
                    continue
                if res.content:
                    content_parts.append(res.content)
                break

            pending = self._buffer + remaining
            self._buffer = ""
            start_idx = pending.find(self.reasoning_start)
            end_idx = pending.find(self.reasoning_end)
            if end_idx != -1 and (start_idx == -1 or end_idx < start_idx):
                # Sentinel: a delimiter, dropped; continue on the remainder.
                if end_idx:
                    content_parts.append(pending[:end_idx])
                remaining = pending[end_idx + len(self.reasoning_end):]
                if not remaining:
                    break
                continue
            if start_idx != -1:
                # Text before the opening tag is content; the inherited parser
                # takes over at the tag.
                if start_idx:
                    content_parts.append(pending[:start_idx])
                rest = super().parse_delta(pending[start_idx:])
                if rest.reasoning_content:
                    reasoning_parts.append(rest.reasoning_content)
                if not self.in_reasoning and rest.content:
                    remaining = rest.content
                    continue
                if rest.content:
                    content_parts.append(rest.content)
                break
            # Withhold a trailing fragment that could still grow into a tag.
            tag_start = pending.rfind("<")
            if tag_start != -1 and (
                    self.reasoning_start.startswith(pending[tag_start:])
                    or self.reasoning_end.startswith(pending[tag_start:])):
                self._buffer = pending[tag_start:]
                pending = pending[:tag_start]
            if pending:
                content_parts.append(pending)
            break

        return ReasoningParserResult(content="".join(content_parts),
                                     reasoning_content="".join(reasoning_parts))
