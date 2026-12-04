# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mistral-Large-4-1T-A52B-NVFP4 / sm_107 / tp target package."""

from __future__ import annotations

from typing import Any

from tensorrt_llm._torch.modeling_v2._native import load_target_ops


def load_ops() -> Any:
    """Idempotently load this target's native CUDA op namespace on demand."""
    return load_target_ops(__name__)


__all__ = ["load_ops"]
