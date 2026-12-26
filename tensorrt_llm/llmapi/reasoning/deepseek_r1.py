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

from .base import BaseReasoningParser, ReasoningParserResult
from .registry import register_reasoning_parser
from .resolvers import (DEEPSEEK_R1_ONLY_MODEL_TYPES, _r1_in_model_path,
                        _resolve_qwen3_reasoning_parser)


@register_reasoning_parser("deepseek-r1",
                           reasoning_at_start=True,
                           prefilled_reasoning_start=True,
                           model_types=DEEPSEEK_R1_ONLY_MODEL_TYPES,
                           resolver=_r1_in_model_path)
@register_reasoning_parser("qwen3",
                           model_types=('qwen3', 'qwen3_moe', 'qwen3_5',
                                        'qwen3_5_moe', 'qwen3_next'),
                           resolver=_resolve_qwen3_reasoning_parser)
@register_reasoning_parser("minimax_m2",
                           reasoning_at_start=True,
                           prefilled_reasoning_start=True,
                           model_types=("minimax_m2", ))
@register_reasoning_parser("minimax_m2_append_think",
                           reasoning_at_start=True,
                           prefilled_reasoning_start=True)
class DeepSeekR1Parser(BaseReasoningParser):
    """
    Reasoning parser for DeepSeek-R1. Reasoning format: <think>(.*)</think>.
    Since the latest official tokenizer_config.json initially adds "<think>\\n" at the end of the prompt
    (https://huggingface.co/deepseek-ai/DeepSeek-R1/blob/main/tokenizer_config.json),
    treat all the text before the </think> tag as `reasoning_content` and the text after as `content`.
    """

    def __init__(self,
                 *,
                 reasoning_at_start: bool = False,
                 prefilled_reasoning_start: bool = False,
                 chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        super().__init__(chat_template_kwargs=chat_template_kwargs)
        self.reasoning_start = "<think>"
        self.reasoning_end = "</think>"
        self.reasoning_at_start = reasoning_at_start
        self.prefilled_reasoning_start = prefilled_reasoning_start
        self.in_reasoning = self.reasoning_at_start
        self._buffer = ""

    def structured_output_format(
        self, content: dict[str, Any],
        chat_template_kwargs: Optional[dict[str,
                                            Any]]) -> Optional[dict[str, Any]]:
        # The template opened the block, so the grammar must not open it again.
        if self.prefilled_reasoning_start and self.reasoning_at_start:
            return self._reasoning_sequence(content, prefilled=True)
        return super().structured_output_format(content, chat_template_kwargs)

    def _create_reasoning_end_result(self, content: str,
                                     reasoning_content: str):
        if len(content) == 0:
            reasoning_parser_result = ReasoningParserResult(
                reasoning_content=reasoning_content)
        elif len(reasoning_content) == 0:
            reasoning_parser_result = ReasoningParserResult(content=content)
        else:
            reasoning_parser_result = ReasoningParserResult(
                content=content, reasoning_content=reasoning_content)
        return reasoning_parser_result

    def parse(self, text: str) -> ReasoningParserResult:
        if not self.reasoning_at_start:
            splits = text.partition(self.reasoning_start)
            if splits[1] == "":
                # no reasoning start tag found
                return ReasoningParserResult(content=text)
            # reasoning start tag found
            # text before reasoning start tag is dropped
            text = splits[2]
        splits = text.partition(self.reasoning_end)
        reasoning_content, content = splits[0], splits[2]
        return ReasoningParserResult(content=content,
                                     reasoning_content=reasoning_content)

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        self._buffer += delta_text
        delta_text = self._buffer
        reasoning_content = None
        content = None
        if (self.reasoning_start.startswith(delta_text)
                or self.reasoning_end.startswith(delta_text)):
            # waiting for more text to determine if it's a reasoning start or end tag
            return ReasoningParserResult()

        if not self.in_reasoning:
            begin_idx = delta_text.find(self.reasoning_start)
            if begin_idx == -1:
                self._buffer = ""
                return ReasoningParserResult(content=delta_text)
            self.in_reasoning = True
            # set reasoning_content, will be processed by the next block
            reasoning_content = delta_text[begin_idx +
                                           len(self.reasoning_start):]

        if self.in_reasoning:
            delta_text = reasoning_content if reasoning_content is not None else delta_text
            end_idx = delta_text.find(self.reasoning_end)
            if end_idx == -1:
                last_idx = delta_text.rfind(self.reasoning_end[0])
                if last_idx != -1 and self.reasoning_end.startswith(
                        delta_text[last_idx:]):
                    self._buffer = delta_text[last_idx:]
                    reasoning_content = delta_text[:last_idx]
                else:
                    self._buffer = ""
                    reasoning_content = delta_text
                return ReasoningParserResult(
                    reasoning_content=reasoning_content)
            reasoning_content = delta_text[:end_idx]
            content = delta_text[end_idx + len(self.reasoning_end):]
            self.in_reasoning = False
            self._buffer = ""
            return ReasoningParserResult(content=content,
                                         reasoning_content=reasoning_content)
        raise RuntimeError(
            "Unreachable code reached in `DeepSeekR1Parser.parse_delta`")

    def finish(self) -> ReasoningParserResult:
        """Flush text withheld by `parse_delta` when the stream ends.

        `parse_delta` holds back a trailing fragment that could still grow
        into a `<think>` / `</think>` tag. If the stream ends while such a
        fragment is buffered - because the response was truncated mid-tag, or
        simply ends with a literal `<` - the fragment is ordinary model output
        and must still be emitted, otherwise it is silently dropped. The
        buffered text is attributed to the block it was withheld in: inside a
        reasoning block it is reasoning content, otherwise it is visible
        content.

        A buffer holding exactly a complete tag is a delimiter rather than
        model output, so it is discarded as it would have been had more text
        followed.
        """
        remaining = self._buffer
        self._buffer = ""
        if not remaining or remaining in (self.reasoning_start,
                                          self.reasoning_end):
            return ReasoningParserResult()
        if self.in_reasoning:
            return ReasoningParserResult(reasoning_content=remaining)
        return ReasoningParserResult(content=remaining)
