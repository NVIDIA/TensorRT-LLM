# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 SM100/u8 fused QKV projection + QK RMSNorm + partial RoPE + P2P op wrappers."""

from __future__ import annotations

import torch

from ...ops.qkv_qk_rope_sm100 import Cell, H3Sm100QkvQkNormRopeP2PBase, h3_qkv_qk_norm_rope
from ...ops.qkv_qk_rope_sm100 import H3Sm100QkvQkNormRope as H3QkvQkNormRope
from ..kernels.qkv_qk_rope_p2p_cute import (
    WORLD_SIZE,
    h3_ulysses_qkv_fmha_out_p2p,
    qkv_qk_rope_p2p_cute,
    qkv_qk_rope_p2p_cute_available,
)


class H3QkvQkNormRopeP2P(H3Sm100QkvQkNormRopeP2PBase):
    """Fused QKV BF16 projection + QK RMSNorm + partial RoPE + Ulysses-8 symm_mem P2P scatter."""

    SUPPORTED_WORLD_SIZES = frozenset({WORLD_SIZE})
    CELLS = (
        Cell(
            "Ulysses-8 sharded MiniMax-H3 DiT fused QKV + QK-Norm + RoPE + P2P scatter",
            dict(tokens=4720, world_size=8),
        ),
    )

    def available(self) -> bool:
        return qkv_qk_rope_p2p_cute_available()

    def can_use(
        self,
        *,
        enabled: bool,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
        group_name: str | None,
    ) -> bool:
        return self._can_use_p2p(
            enabled=enabled,
            weight=weight,
            norm_q_weight=norm_q_weight,
            norm_k_weight=norm_k_weight,
            hidden_states=hidden_states,
            rotary_emb=rotary_emb,
            group_name=group_name,
            world_size=WORLD_SIZE,
        )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        group_name: str,
        heads_first: bool = True,
        row_offset: int = -1,
        s_total: int = -1,
        shard_rows_spec: str = "",
    ) -> torch.Tensor:
        return qkv_qk_rope_p2p_cute(
            x,
            weight,
            norm_q_weight,
            norm_k_weight,
            cos,
            sin,
            group_name,
            heads_first,
            row_offset,
            s_total,
            shard_rows_spec,
        )

    def reference(
        self,
        per_rank_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        rank: int,
        heads_first: bool = True,
    ) -> torch.Tensor:
        return self._reference_p2p(
            per_rank_inputs, weight, norm_q_weight, norm_k_weight, rank, heads_first=heads_first
        )

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        group_name: str,
        heads_first: bool = True,
        row_offset: int = -1,
        s_total: int = -1,
        shard_rows_spec: str = "",
    ) -> None:
        assert isinstance(row_offset, int) and isinstance(s_total, int)
        assert isinstance(shard_rows_spec, str)
        self._validate_common_p2p(
            x, weight, norm_q_weight, norm_k_weight, cos, sin, group_name, heads_first
        )


h3_qkv_qk_norm_rope_p2p = H3QkvQkNormRopeP2P()

__all__ = [
    "H3QkvQkNormRope",
    "H3QkvQkNormRopeP2P",
    "h3_qkv_qk_norm_rope",
    "h3_qkv_qk_norm_rope_p2p",
    "h3_ulysses_qkv_fmha_out_p2p",
]
