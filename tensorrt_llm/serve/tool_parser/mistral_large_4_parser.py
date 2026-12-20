# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim for tensorrt_llm.serve.parsers.tool.mistral_large_4_parser. Add new code there."""

import warnings

from tensorrt_llm.serve.parsers.tool.mistral_large_4_parser import (
    ARGS,
    EOS,
    TOOL_CALLS,
    MistralLarge4ToolParser,
)

warnings.warn(
    "tensorrt_llm.serve.tool_parser.mistral_large_4_parser has moved to "
    "tensorrt_llm.serve.parsers.tool.mistral_large_4_parser and will be removed in a future release.",
    FutureWarning,
    stacklevel=2,
)

__all__ = ["TOOL_CALLS", "ARGS", "EOS", "MistralLarge4ToolParser"]
