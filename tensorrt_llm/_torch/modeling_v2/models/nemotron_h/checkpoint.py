# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Nemotron-H checkpoint conventions shared by both Ultra layouts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import PretrainedConfig


def rms_norm_epsilon(config: PretrainedConfig) -> float:
    """Newer exports can specify both fields. The RMSNorm-specific value wins."""
    eps = getattr(config, "rms_norm_eps", None)
    return config.layer_norm_epsilon if eps is None else eps


def embedding_key(weights: Mapping[str, Any]) -> str:
    """Choose the physical tensor without materializing lazy SafeTensors entries."""
    names = ("backbone.embeddings.weight", "backbone.embedding.weight")
    present = [name for name in names if name in weights]
    if len(present) != 1:
        raise ValueError(f"Ultra requires exactly one embedding weight from {names}, got {present}")
    return present[0]
