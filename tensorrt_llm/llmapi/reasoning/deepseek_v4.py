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

from .base import (BaseReasoningParser, IdentityReasoningParser,
                   ReasoningParserResult)
from .deepseek_r1 import DeepSeekR1Parser
from .registry import register_reasoning_parser


@register_reasoning_parser("deepseek_v4", model_types=('deepseek_v4', ))
class DeepSeekV4ReasoningParser(BaseReasoningParser):
    """DeepSeek-V4 parser selected by thinking-mode chat template kwargs."""

    reasoning_start = "<think>"
    reasoning_end = "</think>"

    def __init__(
        self,
        *,
        chat_template_kwargs: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(chat_template_kwargs=chat_template_kwargs)
        chat_template_kwargs = chat_template_kwargs or {}
        thinking = bool(
            chat_template_kwargs.get("thinking", False)
            or chat_template_kwargs.get("enable_thinking", False))
        if thinking:
            self._parser = DeepSeekR1Parser(
                reasoning_at_start=True,
                chat_template_kwargs=chat_template_kwargs,
            )
        else:
            self._parser = IdentityReasoningParser(
                chat_template_kwargs=chat_template_kwargs)

    def structured_output_format(
        self, content: dict[str, Any],
        chat_template_kwargs: Optional[dict[str,
                                            Any]]) -> Optional[dict[str, Any]]:
        """Omit the opener in thinking mode, where the prompt ends with it."""
        if getattr(self._parser, "reasoning_at_start", False):
            return self._reasoning_sequence(content, prefilled=True)
        return super().structured_output_format(content, chat_template_kwargs)

    def parse(self, text: str) -> ReasoningParserResult:
        return self._parser.parse(text)

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        return self._parser.parse_delta(delta_text)

    def finish(self) -> ReasoningParserResult:
        return self._parser.finish()
