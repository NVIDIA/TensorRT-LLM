# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim for tensorrt_llm.serve.parsers.tool.gemma4_parser. Add new code there."""

import warnings

from tensorrt_llm.serve.parsers.tool.gemma4_parser import (
    BOT_TOKEN,
    CALL_PREFIX,
    EOT_TOKEN,
    STRING_DELIM,
    Gemma4ToolParser,
)

warnings.warn(
    "tensorrt_llm.serve.tool_parser.gemma4_parser has moved to "
    "tensorrt_llm.serve.parsers.tool.gemma4_parser and will be removed in a future release.",
    FutureWarning,
    stacklevel=2,
)

__all__ = ["BOT_TOKEN", "EOT_TOKEN", "STRING_DELIM", "CALL_PREFIX", "Gemma4ToolParser"]
