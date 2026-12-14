# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim for tensorrt_llm.serve.parsers.tool.minimax_m3_parser. Add new code there."""

import warnings

from tensorrt_llm.serve.parsers.tool.minimax_m3_parser import MiniMaxM3ToolParser

warnings.warn(
    "tensorrt_llm.serve.tool_parser.minimax_m3_parser has moved to "
    "tensorrt_llm.serve.parsers.tool.minimax_m3_parser and will be removed in a future release.",
    FutureWarning,
    stacklevel=2,
)

__all__ = ["MiniMaxM3ToolParser"]
