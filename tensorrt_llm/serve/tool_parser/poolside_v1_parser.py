# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim for tensorrt_llm.serve.parsers.tool.poolside_v1_parser. Add new code there."""

import warnings

from tensorrt_llm.serve.parsers.tool.poolside_v1_parser import (
    ARG_KEY_END,
    ARG_KEY_START,
    ARG_VALUE_END,
    ARG_VALUE_START,
    TOOL_CALL_END,
    TOOL_CALL_START,
    PoolsideV1ToolParser,
)

warnings.warn(
    "tensorrt_llm.serve.tool_parser.poolside_v1_parser has moved to "
    "tensorrt_llm.serve.parsers.tool.poolside_v1_parser and will be removed in a future release.",
    FutureWarning,
    stacklevel=2,
)

__all__ = [
    "TOOL_CALL_START",
    "TOOL_CALL_END",
    "ARG_KEY_START",
    "ARG_KEY_END",
    "ARG_VALUE_START",
    "ARG_VALUE_END",
    "PoolsideV1ToolParser",
]
