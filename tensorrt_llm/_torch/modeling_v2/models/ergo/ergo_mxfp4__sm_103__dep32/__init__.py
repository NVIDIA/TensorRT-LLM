# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo DEP32 generation and verification on eight GB300 trays."""

from tensorrt_llm._torch.modeling_v2._native import load_target_ops
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    native_ops = load_target_ops(__name__)
except NoTarget:
    # The decode target can still use the standard expert exchange.
    native_ops = None
