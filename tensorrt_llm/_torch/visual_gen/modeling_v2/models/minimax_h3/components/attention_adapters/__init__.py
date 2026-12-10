# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-catalog-entry attention adapters and dispatch for MiniMax-H3."""

from .base import H3AdapterBase, H3AttentionAdapter, H3PaddingDelivery, filter_adapter_inputs
from .block_sparse import H3BlockSparseAttention
from .cudnn import H3CudnnAttention
from .cute_fmha import H3CuteFMHAAttention
from .deco import H3DeCoAttention, H3DeCoUnquantizedAttention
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
from .prims_dense import H3PrimsDenseAttention, PrimTSValueGrouping
from .prims_routed import H3PrimsRoutedAttention
from .scheduled_quant import H3ScheduledQuantAttention
from .scheduled_sparse import H3ScheduledSparseAttention
from .skip_softmax_threshold import H3SkipSoftmax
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
    "H3DeCoUnquantizedAttention",
    "H3FA4Attention",
    "H3FlashInferAttention",
    "H3PaddingDelivery",
    "H3PrimsDenseAttention",
    "H3PrimsRoutedAttention",
    "H3ScheduledQuantAttention",
    "H3ScheduledSparseAttention",
    "H3SkipSoftmax",
    "H3SolAttention",
    "H3TrtllmContextAttention",
    "H3VanillaAttention",
    "PADDED_ATTENTION",
    "PrimTSValueGrouping",
    "create_h3_attention",
    "filter_adapter_inputs",
    "h3_attention_classes",
    "key_padding",
    "padded_attention_summary",
    "padding_delivery",
    "resolve_h3_attention_cls",
    "takes_token_tags",
]
