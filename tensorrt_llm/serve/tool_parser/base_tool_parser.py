# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim for tensorrt_llm.serve.parsers.tool.base_tool_parser. Add new code there."""

import warnings

from tensorrt_llm.serve.parsers.tool.base_tool_parser import (
    BaseToolParser, warn_if_tool_call_unparsed)

warnings.warn(
    "tensorrt_llm.serve.tool_parser.base_tool_parser has moved to "
    "tensorrt_llm.serve.parsers.tool.base_tool_parser and will be removed in a future release.",
    FutureWarning,
    stacklevel=2,
)

__all__ = ['warn_if_tool_call_unparsed', 'BaseToolParser']
