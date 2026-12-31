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

"""Reasoning parser interfaces shared by LLM and serving."""

from .base import BaseReasoningParser, IdentityReasoningParser, ReasoningParserResult
from .registry import (
    REASONING_PARSERS,
    ReasoningParserFactory,
    detect_auto_reasoning_parser,
    register_reasoning_parser,
    resolve_auto_reasoning_parser,
)
from .resolvers import AutoReasoningParserResult

__all__ = [
    "ReasoningParserResult",
    "BaseReasoningParser",
    "IdentityReasoningParser",
    "ReasoningParserFactory",
    "REASONING_PARSERS",
    "register_reasoning_parser",
    "resolve_auto_reasoning_parser",
    "detect_auto_reasoning_parser",
    "AutoReasoningParserResult",
]
