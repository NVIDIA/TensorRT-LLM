# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim for tensorrt_llm.serve.parsers.tool.core_types. Add new code there."""

import warnings

from tensorrt_llm.serve.parsers.tool.core_types import (
    StreamingParseResult,
    StructureInfo,
    ToolCallItem,
)

warnings.warn(
    "tensorrt_llm.serve.tool_parser.core_types has moved to "
    "tensorrt_llm.serve.parsers.tool.core_types and will be removed in a future release.",
    FutureWarning,
    stacklevel=2,
)

__all__ = ["ToolCallItem", "StreamingParseResult", "StructureInfo"]
