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

from typing import Optional

from .kimi_k3 import KimiK3ReasoningParser
from .registry import register_reasoning_parser


@register_reasoning_parser("kimi_k31", model_types=('kimi_k31', ))
class KimiK31ReasoningParser(KimiK3ReasoningParser):
    """Kimi K3's parser; Kimi K3.1's chat template ends the generation prompt inside the think
    channel when thinking is on and inside the response channel when it is off, so the mode is
    read off the rendered prompt."""

    resolves_thinking_from_prompt = True
    reasoning_start = "<|open|>think<|sep|>"
    reasoning_end = "<|close|>think<|sep|>"

    @classmethod
    def resolve_unmarked_prompt(cls, tail: str) -> Optional[bool]:
        """A prompt that opens the response channel has thinking off."""
        return False if tail.endswith(cls.OPEN + "response" + cls.SEP) else None
