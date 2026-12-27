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

from .glm import GlmReasoningParser
from .registry import register_reasoning_parser


@register_reasoning_parser("qwen4",
                           reasoning_at_start=True,
                           model_types=('qwen4_moe', ))
class Qwen4ReasoningParser(GlmReasoningParser):
    """Reasoning parser for Qwen4 (prefills ``<think>``, or ``<think></think>`` when off)."""

    needs_raw_special_tokens = True

    def __init__(
        self,
        *,
        reasoning_at_start: bool = False,
        chat_template_kwargs: Optional[dict[str, Any]] = None,
    ) -> None:
        if chat_template_kwargs:
            from tensorrt_llm.inputs.qwen4_thinking import \
                resolve_qwen4_thinking_enabled

            chat_template_kwargs = {
                **chat_template_kwargs,
                "enable_thinking":
                resolve_qwen4_thinking_enabled(chat_template_kwargs),
            }
        super().__init__(
            reasoning_at_start=reasoning_at_start,
            chat_template_kwargs=chat_template_kwargs,
        )

    def structured_output_format(
        self, content: dict[str, Any],
        chat_template_kwargs: Optional[dict[str,
                                            Any]]) -> Optional[dict[str, Any]]:
        """Place structured output after the prefilled ``<think>`` block when thinking is on."""
        from tensorrt_llm.inputs.qwen4_thinking import \
            resolve_qwen4_thinking_enabled

        if not resolve_qwen4_thinking_enabled(chat_template_kwargs):
            return None
        return self._reasoning_sequence(content, prefilled=True)
