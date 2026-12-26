# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim for tensorrt_llm.serve.parsers.tool.tool_parser_factory. Add new code there."""

import warnings

from tensorrt_llm.serve.parsers.tool.tool_parser_factory import (
    MODEL_TYPE_TO_TOOL_PARSER,
    ToolParserFactory,
    resolve_auto_tool_parser,
)

warnings.warn(
    "tensorrt_llm.serve.tool_parser.tool_parser_factory has moved to "
    "tensorrt_llm.serve.parsers.tool.tool_parser_factory and will be removed in a future release.",
    FutureWarning,
    stacklevel=2,
)

__all__ = ["MODEL_TYPE_TO_TOOL_PARSER", "resolve_auto_tool_parser", "ToolParserFactory"]
