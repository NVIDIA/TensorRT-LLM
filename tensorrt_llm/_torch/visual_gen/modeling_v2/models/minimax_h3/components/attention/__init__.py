# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 attention layers and per-catalog-entry attention adapters."""

from .base import H3AdapterBase, H3AttentionAdapter, H3PaddingDelivery, filter_adapter_inputs
from .block_sparse import H3BlockSparseAttention
from .cudnn import H3CudnnAttention
from .cute_fmha import H3CuteFMHAAttention
from .deco import H3DeCoAttention
from .dispatch import (
    PADDED_ATTENTION,
    create_h3_attention,
    h3_attention_classes,
    key_padding,
    padded_attention_summary,
    padding_delivery,
    resolve_h3_attention_cls,
    takes_token_tags,
)
from .fa4 import H3FA4Attention
from .flashinfer import H3FlashInferAttention
from .layer import MiniMaxH3Attention, MiniMaxH3RotaryPosEmbed, MiniMaxH3VSAAttention, QKVMode
from .prims_dense import H3PrimsDenseAttention, PrimTSValueGrouping
from .prims_routed import H3PrimsRoutedAttention
from .scheduled_sparse import H3ScheduledSparseAttention
from .sol import H3SolAttention
from .trtllm_context import H3TrtllmContextAttention
from .vanilla import H3VanillaAttention

__all__ = [
    "H3AdapterBase",
    "H3AttentionAdapter",
    "H3BlockSparseAttention",
    "H3CudnnAttention",
    "H3CuteFMHAAttention",
    "H3DeCoAttention",
    "H3FA4Attention",
    "H3FlashInferAttention",
    "H3PaddingDelivery",
    "H3PrimsDenseAttention",
    "H3PrimsRoutedAttention",
    "H3ScheduledSparseAttention",
    "H3SolAttention",
    "H3TrtllmContextAttention",
    "H3VanillaAttention",
    "MiniMaxH3Attention",
    "MiniMaxH3RotaryPosEmbed",
    "MiniMaxH3VSAAttention",
    "PADDED_ATTENTION",
    "PrimTSValueGrouping",
    "QKVMode",
    "create_h3_attention",
    "filter_adapter_inputs",
    "h3_attention_classes",
    "key_padding",
    "padded_attention_summary",
    "padding_delivery",
    "resolve_h3_attention_cls",
    "takes_token_tags",
]
