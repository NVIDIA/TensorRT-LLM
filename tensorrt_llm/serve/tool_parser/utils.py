# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim for tensorrt_llm.serve.parsers.tool.utils. Add new code there."""

import warnings

from tensorrt_llm.serve.parsers.tool.utils import (find_common_prefix,
                                                   infer_type_from_json_schema,
                                                   is_complete_json,
                                                   partial_json_loads)

warnings.warn(
    "tensorrt_llm.serve.tool_parser.utils has moved to "
    "tensorrt_llm.serve.parsers.tool.utils and will be removed in a future release.",
    FutureWarning,
    stacklevel=2,
)

__all__ = [
    'find_common_prefix', 'partial_json_loads', 'is_complete_json',
    'infer_type_from_json_schema'
]
