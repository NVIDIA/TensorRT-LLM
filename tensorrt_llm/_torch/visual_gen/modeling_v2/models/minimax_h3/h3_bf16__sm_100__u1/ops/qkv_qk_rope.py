# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM100/u1 fused QKV projection + QK RMSNorm + partial RoPE op wrapper."""

from __future__ import annotations

import torch

from ...ops.qkv_qk_rope_sm100 import H3Sm100QkvQkNormRope
from ..kernels.qkv_qk_rope_u1_cute import qkv_qk_rope_with_norm_cute


class H3QkvQkNormRope(H3Sm100QkvQkNormRope):
    """SM100/u1 QKV+QK-Norm+RoPE wrapper adding ``with_norm`` head-norm-max epilogue output."""

    def with_norm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused QKV+QK-Norm+RoPE returning ``(q, k, v, head_norm_max)`` for DiT attention."""
        return qkv_qk_rope_with_norm_cute(x, weight, norm_q_weight, norm_k_weight, cos, sin)


h3_qkv_qk_norm_rope = H3QkvQkNormRope()

__all__ = ["H3QkvQkNormRope", "h3_qkv_qk_norm_rope"]
