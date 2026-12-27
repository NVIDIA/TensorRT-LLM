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


@register_reasoning_parser("qwen3_5",
                           reasoning_at_start=True,
                           model_types=('qwen3_5_moe_text', 'qwen4_exp'))
class Qwen35ReasoningParser(GlmReasoningParser):
    """Reasoning parser for Qwen3.5/Qwen3.8 (prefills ``<think>``, or ``<think></think>`` when off)."""

    def structured_output_format(
        self, content: dict[str, Any],
        chat_template_kwargs: Optional[dict[str,
                                            Any]]) -> Optional[dict[str, Any]]:
        if (chat_template_kwargs or {}).get("enable_thinking") is False:
            return None
        return self._reasoning_sequence(content, prefilled=True)
