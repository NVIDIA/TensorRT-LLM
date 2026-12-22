# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim for tensorrt_llm.serve.parsers.tool.glm4_parser. Add new code there."""

import warnings

from tensorrt_llm.serve.parsers.tool.glm4_parser import (
    Glm4ToolParser,
    get_argument_type,
    parse_argument_pairs,
    parse_argument_text,
    parse_arguments,
)

warnings.warn(
    "tensorrt_llm.serve.tool_parser.glm4_parser has moved to "
    "tensorrt_llm.serve.parsers.tool.glm4_parser and will be removed in a future release.",
    FutureWarning,
    stacklevel=2,
)

__all__ = [
    "parse_argument_text",
    "get_argument_type",
    "parse_arguments",
    "parse_argument_pairs",
    "Glm4ToolParser",
]
