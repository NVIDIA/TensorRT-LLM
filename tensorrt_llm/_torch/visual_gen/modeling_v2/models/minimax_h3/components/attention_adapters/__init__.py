# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-catalog-entry attention adapters and dispatch for MiniMax-H3."""

from .base import (
    H3AdapterBase,
    H3AttentionAdapter,
    H3PaddingDelivery,
    H3StepContext,
    filter_adapter_inputs,
)
from .block_sparse import H3BlockSparseAttention
from .cudnn import H3CudnnAttention, H3CudnnCache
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
    takes_step_context,
    takes_token_tags,
)
from .fa4 import H3FA4Attention
from .flashinfer import H3FlashInferAttention, H3FlashInferCache
from .prims_dense import (
    H3PrimsDenseAttention,
    H3PrimsDensePlanCache,
    PrimTSValueGrouping,
    vc_smooth_phase,
)
from .prims_routed import H3PrimsRoutedAttention, H3PrimsRoutedPlanCache
from .runtime import H3AttentionRuntime, H3SharedResource
from .scheduled_quant import H3ScheduledQuantAttention
from .scheduled_sparse import H3ScheduledSparseAttention
from .skip_softmax_threshold import H3SkipSoftmax
from .sol import H3SolAttention, H3SolSdpaDenseAttention
from .trtllm_context import MAX_THOP_WORKSPACES, H3TrtllmContextAttention, H3TrtllmWorkspaceCache
from .vanilla import H3VanillaAttention

__all__ = [
    "H3AdapterBase",
    "H3AttentionAdapter",
    "H3AttentionRuntime",
    "H3BlockSparseAttention",
    "H3CudnnAttention",
    "H3CudnnCache",
    "H3CuteFMHAAttention",
    "H3DeCoAttention",
    "H3DeCoUnquantizedAttention",
    "H3FA4Attention",
    "H3FlashInferAttention",
    "H3FlashInferCache",
    "H3PaddingDelivery",
    "H3PrimsDenseAttention",
    "H3PrimsDensePlanCache",
    "H3PrimsRoutedAttention",
    "H3PrimsRoutedPlanCache",
    "H3ScheduledQuantAttention",
    "H3ScheduledSparseAttention",
    "H3SharedResource",
    "H3SkipSoftmax",
    "H3SolAttention",
    "H3SolSdpaDenseAttention",
    "H3StepContext",
    "H3TrtllmContextAttention",
    "H3TrtllmWorkspaceCache",
    "H3VanillaAttention",
    "MAX_THOP_WORKSPACES",
    "PADDED_ATTENTION",
    "PrimTSValueGrouping",
    "create_h3_attention",
    "filter_adapter_inputs",
    "h3_attention_classes",
    "key_padding",
    "padded_attention_summary",
    "padding_delivery",
    "resolve_h3_attention_cls",
    "takes_step_context",
    "takes_token_tags",
    "vc_smooth_phase",
]
