# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 attention layers and per-backend catalog attention adapters."""

from .adapters import (
    H3CudnnAttention,
    H3CuteFMHAAttention,
    H3DeCoAttention,
    H3FA4Attention,
    H3FlashInferAttention,
    H3SolAttention,
    H3VanillaAttention,
)
from .dispatch import (
    PADDED_ATTENTION,
    H3AttentionAdapter,
    create_h3_attention,
    h3_attention_classes,
    key_padding,
    resolve_h3_attention_cls,
    takes_token_tags,
)
from .layer import MiniMaxH3Attention, MiniMaxH3RotaryPosEmbed, MiniMaxH3VSAAttention, QKVMode
from .prims_dense import H3PrimsDenseAttention, PrimTSValueGrouping
from .prims_routed import H3PrimsRoutedAttention, H3TrtllmSolAttention
from .trtllm_context import H3TrtllmContextAttention

__all__ = [
    "H3AttentionAdapter",
    "H3CudnnAttention",
    "H3CuteFMHAAttention",
    "H3DeCoAttention",
    "H3FA4Attention",
    "H3FlashInferAttention",
    "H3PrimsDenseAttention",
    "H3PrimsRoutedAttention",
    "H3SolAttention",
    "H3TrtllmContextAttention",
    "H3TrtllmSolAttention",
    "H3VanillaAttention",
    "MiniMaxH3Attention",
    "MiniMaxH3RotaryPosEmbed",
    "MiniMaxH3VSAAttention",
    "PADDED_ATTENTION",
    "PrimTSValueGrouping",
    "QKVMode",
    "create_h3_attention",
    "h3_attention_classes",
    "key_padding",
    "resolve_h3_attention_cls",
    "takes_token_tags",
]
