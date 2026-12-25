# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim for tensorrt_llm.serve.parsers.tool. Add new code there."""

import warnings

from tensorrt_llm.serve.parsers.tool import ToolParserFactory

warnings.warn(
    "tensorrt_llm.serve.tool_parser has moved to "
    "tensorrt_llm.serve.parsers.tool and will be removed in a future release.",
    FutureWarning,
    stacklevel=2,
)

__all__ = ["ToolParserFactory"]
