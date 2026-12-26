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

from .deepseek_v4 import DeepSeekV4ReasoningParser
from .registry import register_reasoning_parser


@register_reasoning_parser("deepseek_v41",
                           model_types=('deepseek_v41', 'deepseek_v41_text'))
class DeepSeekV41ReasoningParser(DeepSeekV4ReasoningParser):
    """DeepSeek-V4.1 reasoning adapter.

    V4.1 keeps V4's ``<think>...</think>`` reasoning protocol and thinking
    controls.  The dedicated adapter makes the model-version pairing explicit
    while intentionally inheriting the shared wire-format implementation.
    """
