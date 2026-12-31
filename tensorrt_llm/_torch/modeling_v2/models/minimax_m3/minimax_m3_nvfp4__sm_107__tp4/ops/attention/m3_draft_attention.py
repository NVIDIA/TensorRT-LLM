# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Eagle3 drafter layer's attention on the TRTLLM backend: RoPE, KV-cache append and causal attention."""

from __future__ import annotations

import torch as torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs as AttentionForwardArgs,
)
from tensorrt_llm._torch.attention.backends.interface import (
    PredefinedAttentionMask as PredefinedAttentionMask,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell
from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper as OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.draft_attention import (
    GroupedDraftAttentionBase,
)
from tensorrt_llm.functional import PositionEmbeddingType as PositionEmbeddingType
from tensorrt_llm.functional import RotaryScalingType as RotaryScalingType


class M3DraftAttention(GroupedDraftAttentionBase):
    """The drafter layer's attention over its fused QKV rows ``qkv`` [T, (q + 2 kv) heads x 128] (bf16): the
    backend applies the drafter's RoPE (fused), appends K / V to the drafter layer's paged cache (FP8, the target's
    NVFP4 cache keeps its draft layer in FP8) and runs causal attention over the step's live rows (``metadata``
    ``num_tokens``); returns [num_tokens, q heads x 128] bf16.

    ``backend`` (``TrtllmAttention``) and ``metadata`` are the runtime's objects for the drafter layer and step.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(why="first draft pass of a 4-request verify (4 x 4 rows)", spec=dict(reqs=4, qlen=4)),
        Cell(why="a later draft pass, one row per request", spec=dict(reqs=8, qlen=1)),
        Cell(why="a context chunk's draft rows", spec=dict(reqs=1, context=512)),
    )

    def reference(self, backend, qkv: torch.Tensor, metadata) -> torch.Tensor:
        assert backend.num_kv_heads == 1, "mirrors the one-KV-head-per-rank layout only"
        return super().reference(backend, qkv, metadata)


m3_draft_attention = M3DraftAttention()
